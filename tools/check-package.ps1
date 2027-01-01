# PowerShell 7. Unpack locally produced archives and test the extracted CLI.
# Only the benchmark artifacts directory gets links to the installed DLLs.
param([Parameter(Mandatory)][string]$Packages,
      [Parameter(Mandatory)][string]$Reference,
      [Parameter(Mandatory)][string]$Out,
      [string]$CudaBin="$env:CUDA_PATH/bin")
$ErrorActionPreference = "Stop"
if (Test-Path $Out) { throw "Choose a new output directory" }
$root = (New-Item -ItemType Directory $Out).FullName
$ref = (Resolve-Path -LiteralPath $Reference).Path
$params = (Get-Content "$ref/manifest.json" -Raw | ConvertFrom-Json).args
if ($params.lora.Count -or $params.noise -or $params.rng -ne "cpu") {
    throw "Use a standalone, CPU-seeded reference without LoRA or injected noise"
}
$libs = (New-Item -ItemType Directory "$root/cublas").FullName
foreach ($dll in "cublas64_12.dll","cublasLt64_12.dll") {
    $source = (Resolve-Path -LiteralPath "$CudaBin/$dll").Path
    try {
        [void](New-Item -ItemType SymbolicLink -Path "$libs/$dll" -Target $source)
    } catch {
        Copy-Item -LiteralPath $source -Destination "$libs/$dll"
    }
}
$hashes = @{}
foreach ($flavor in "dual","cuda","vulkan") {
    $files = @(Get-ChildItem -LiteralPath $Packages -File -Filter "*-win-x64-$flavor.zip")
    if ($files.Count -ne 1) { throw "Need exactly one $flavor archive" }
    $path = "$root/$flavor"
    Expand-Archive -LiteralPath $files[0].FullName -DestinationPath $path
    $exe = "$path/anima-cli.exe"
    $digest = (Get-FileHash -LiteralPath $exe).Hash
    if ((Get-Content "$path/SHA256SUMS.txt" -Raw).Trim() -ne "$digest  anima-cli.exe") {
        throw "Binary checksum mismatch in $flavor"
    }
    $backends = if ($flavor -eq "dual") { "cuda","vulkan" } else { $flavor }
    foreach ($backend in $backends) {
        $d = (New-Item -ItemType Directory -Path "$root/$flavor-$backend").FullName
        $info = [Diagnostics.ProcessStartInfo]::new($exe)
        $info.UseShellExecute = $false
        $info.CreateNoWindow = $true
        $info.WorkingDirectory = $path
        $info.RedirectStandardError = $true
        $info.RedirectStandardOutput = $true
        foreach ($key in @($info.Environment.Keys)) {
            if ($key -match "^(CUDA|PYTHON|VIRTUAL_ENV|CONDA|ANIMA_)") {
                [void]$info.Environment.Remove($key)
            }
        }
        $info.Environment["PATH"] = "$env:SystemRoot/System32;$env:SystemRoot"
        if ($backend -eq "cuda") { $info.Environment["PATH"] += ";$libs" }
        $flags = @("validate","--backend",$backend,"--dump","$d/trace","--reference",$ref,
                   "--output","$d/result.png")
        if ($backend -eq "vulkan") { $flags += "--vulkan-precise" } else { $flags += @("--precision","precise") }
        foreach ($field in "model","text_encoder","vae","prompt","negative","steps","sampler",
                           "scheduler","width","height","shift","cfg","seed") {
            $flags += @(("--"+$field.Replace("_","-")),[string]$params.$field)
        }
        foreach ($flag in $flags) { $info.ArgumentList.Add([string]$flag) }
        $proc = [Diagnostics.Process]::Start($info)
        $stdout = $proc.StandardOutput.ReadToEndAsync()
        $stderr = $proc.StandardError.ReadToEndAsync()
        $modules = [Collections.Generic.HashSet[string]]::new()
        while (-not $proc.WaitForExit(250)) {
            $proc.Refresh()
            if (-not $proc.HasExited) {
                foreach ($m in $proc.Modules) { [void]$modules.Add($m.ModuleName.ToLowerInvariant()) }
            }
        }
        $stdout.GetAwaiter().GetResult() | Set-Content "$d/report.jsonl"
        $stderr.GetAwaiter().GetResult() | Set-Content "$d/progress.log"
        $modules | Sort-Object | Set-Content "$d/modules.txt"
        $exit = $proc.ExitCode
        $proc.Dispose()
        if ($exit -ne 0) { throw "$flavor-$backend exited with $exit. See $d/progress.log" }
        if ($modules -match "^(nvrtc|python[0-9]|torch|onnxruntime)") {
            throw "Unexpected dependency in $flavor-$backend"
        }
        if ($backend -eq "vulkan" -and ($modules -match "^cublas")) {
            throw "Unexpected cuBLAS in Vulkan run"
        }
        $png = (Get-FileHash -LiteralPath "$d/result.png").Hash
        if ($flavor -eq "dual") { $hashes[$backend] = $png }
        if ($hashes[$backend] -ne $png) { throw "Different generated PNGs for $backend" }
        "$flavor $backend passed, SHA256 $digest, PNG $png"
    }
}
