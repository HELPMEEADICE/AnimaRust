# PowerShell 7. Track process memory separately from backend accounting.
param([Parameter(Mandatory)][string]$Models,[string]$Exe="target/release/anima-cli.exe",
      [string]$Out="artifacts/stress", [string]$Backend="cuda", [int]$Count=100)
$ErrorActionPreference="Stop"
if (Test-Path $Out) {throw "Provide a fresh output directory for the stress run"}
[void](New-Item -ItemType Directory -Force $Out)
$start=[Diagnostics.ProcessStartInfo]::new((Resolve-Path $Exe).Path)
$start.CreateNoWindow=$true
$start.UseShellExecute=$false
$start.RedirectStandardOutput=$true
$start.RedirectStandardError=$true
foreach ($arg in @("generate","--model","$Models/Stable-diffusion/anima-base-v1.0.safetensors",
    "--text-encoder","$Models/text_encoder/qwen_3_06b_base.safetensors",
    "--vae","$Models/VAE/qwen_image_vae.safetensors",
    "--backend",$Backend,"--prompt","masterpiece, scenery, wooden cabin by a mountain lake, pine trees, blue sky",
    "--negative","low quality, blurry","--cfg","4","--steps","4","--width","256","--height","256",
    "--seed","1234","--batch-size","$Count","--output","$Out/stress.png")) {$start.ArgumentList.Add($arg)}
$proc=[Diagnostics.Process]::Start($start)
$stdout=$proc.StandardOutput.ReadToEndAsync()
$stderr=$proc.StandardError.ReadToEndAsync()
$samples=while (-not $proc.WaitForExit(200)) {
    $proc.Refresh()
    if (-not $proc.HasExited) {
        [pscustomobject]@{
            files=(Get-ChildItem $Out -Filter '*.png' -File).Count
            rss=$proc.WorkingSet64
            private_bytes=$proc.PrivateMemorySize64
            peak_rss=$proc.PeakWorkingSet64
        }
    }
}
$stderr.GetAwaiter().GetResult() | Set-Content "$Out/progress.log"
$stdout.GetAwaiter().GetResult().Trim() | Set-Content "$Out/results.jsonl"
$samples | Export-Csv "$Out/memory.csv" -NoTypeInformation
if ($proc.ExitCode -ne 0) {throw "Generation stopped with exit code $($proc.ExitCode)"}
$proc.Dispose()
$images=Get-ChildItem $Out -Filter '*.png' -File
$stats=Get-Content "$Out/results.jsonl" | ConvertFrom-Json
if ($images.Count -ne $Count -or $stats.Count -ne $Count) {throw "Missing outputs"}
$stats | Measure-Object live_mib,peak_mib -Minimum -Maximum
$samples | Measure-Object rss,private_bytes,peak_rss -Minimum -Maximum
