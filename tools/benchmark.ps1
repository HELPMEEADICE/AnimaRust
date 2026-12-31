# PowerShell 7. Compare repeated native calls with identical inference settings.
param([Parameter(Mandatory)][string]$Models,
      [string]$Exe = "target/release/anima-cli.exe",
      [string]$Directory = "artifacts/benchmark",
      [string[]]$Cases = @("cuda", "online", "vulkan"),
      [int]$Count = 3,
      [ValidateSet("euler","euler-a","dpmpp-2m")][string]$Solver = "euler",
      [switch]$VulkanPrecise, [switch]$VulkanFast)
$ErrorActionPreference = "Stop"
[void](New-Item -ItemType Directory -Force $Directory)
$common = @("--model", "$Models/Stable-diffusion/anima-base-v1.0.safetensors",
            "--text-encoder","$Models/text_encoder/qwen_3_06b_base.safetensors",
            "--vae","$Models/VAE/qwen_image_vae.safetensors",
            "--prompt","masterpiece, best quality, scenery, a small red cabin beside a lake, mountains, pine trees, blue sky, clouds, sunlight, reflection",
            "--negative","low quality, blurry, worst quality",
            "--seed", "1234", "--steps", "12", "--cfg", "4", "--shift", "1",
            "--width", "512", "--height", "512", "--batch-size", "$Count")
$schedule = @{"euler"="uniform";"euler-a"="simple";"dpmpp-2m"="normal"}
$common += @("--sampler",$Solver,"--scheduler",$schedule[$Solver])
foreach($case in $Cases) {
    $start = [Diagnostics.ProcessStartInfo]::new((Resolve-Path $Exe).Path)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    [void]$start.Environment.Remove("ANIMA_ONLINE_ATTENTION")
    $backend = $case
    if ($case -eq "online") {
        $start.Environment["ANIMA_ONLINE_ATTENTION"] = "1"
        $backend = "cuda"
    }
    foreach ($argument in (@("benchmark","--backend",$backend,"--output","$Directory/$case.png") + $common)) {
        $start.ArgumentList.Add($argument)
    }
    if ($VulkanFast -and $backend -eq "vulkan") {
        $start.ArgumentList.Add("--vulkan-fast")
    }
    if ($VulkanPrecise -and $backend -eq "vulkan") {
        $start.ArgumentList.Add("--vulkan-precise")
    }
    $proc = [Diagnostics.Process]::Start($start)
    $read = $proc.StandardOutput.ReadToEndAsync()
    $rss = 0
    while (-not $proc.WaitForExit(100)) {
        $proc.Refresh()
        if (-not $proc.HasExited) {
            $rss = [math]::Max([long]$rss, [long]$proc.PeakWorkingSet64)
        }
    }
    $lines = $read.GetAwaiter().GetResult().Trim()
    if ($proc.ExitCode -ne 0) { throw "$case failed ($($proc.ExitCode))" }
    $proc.Dispose()
    $lines | Set-Content "$Directory/$case.jsonl"
    $rss | Set-Content "$Directory/$case.rss"
    Write-Output "$case peak working set $rss bytes"
    Write-Output $lines
}

