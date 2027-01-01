# PowerShell 7. Unpack locally produced archives and test the extracted CLI.
# Only the benchmark artifacts directory gets links to the installed DLLs.
param([Parameter(Mandatory)][string]$Packages,
      [Parameter(Mandatory)][string]$Reference,
      [Parameter(Mandatory)][string]$Out,
      [string]$CudaBin="$env:CUDA_PATH/bin",
      [switch]$ExactSteps)
$ErrorActionPreference = "Stop"
if (Test-Path -LiteralPath $Out) { throw "Choose a new output directory" }
$ref = (Resolve-Path -LiteralPath $Reference).Path
$manifest = Get-Content -LiteralPath "$ref/manifest.json" -Raw | ConvertFrom-Json
$params = $manifest.args
if ($manifest.profile -or $manifest.step_inputs_sha256 -or $params.lora.Count -or
        $params.noise -or $params.rng -ne "cpu" -or $params.latent -or $params.benchmark) {
    throw "Use a full Precise CPU-seeded reference without LoRA or injected tensors"
}
$expected = @($manifest.shapes.PSObject.Properties.Name)
$depth = @($expected -cmatch '^block[0-9]+$').Count
if ($depth -notin 28,40 -or $params.steps -lt 1) { throw "Incomplete reference" }
$required = @("noise","rope","attn","vae","rgb","pred","neg_pred","cond","neg_cond",
              "text","neg_text","qwen_ids","neg_qwen_ids","t5_ids","neg_t5_ids")
for ($i = 0; $i -lt $depth; $i++) { $required += "block$i" }
for ($i = 1; $i -le $params.steps; $i++) { $required += "step$i" }
if (Compare-Object $required $expected -CaseSensitive) { throw "Missing or unexpected reference nodes" }

function New-IsolatedPackageProcess([string]$Path, [string]$LibraryPath) {
    $info = [Diagnostics.ProcessStartInfo]::new("$Path/anima-cli.exe")
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.WorkingDirectory = $Path
    $info.RedirectStandardError = $true
    $info.RedirectStandardOutput = $true
    foreach ($key in @($info.Environment.Keys)) {
        if ($key -match "^(CUDA|PYTHON|VIRTUAL_ENV|CONDA|ANIMA_)") {
            [void]$info.Environment.Remove($key)
        }
    }
    $info.Environment["PATH"] = "$env:SystemRoot/System32;$env:SystemRoot"
    if ($LibraryPath) { $info.Environment["PATH"] += ";$LibraryPath" }
    return $info
}

function Assert-PrecisePackageReport([string]$Directory, [string]$Backend) {
    $records = @(Get-Content -LiteralPath "$Directory/report.jsonl" |
        Where-Object { $_.Trim() } | ConvertFrom-Json)
    $summary = $records[-1]
    $stages = @($records | Where-Object { $_.stage } | ForEach-Object { $_.stage })
    if ($records.Count -ne $expected.Count + 1 -or (Compare-Object $expected $stages -CaseSensitive) -or
            $summary.precision.mode -ne "precise" -or -not $summary.precision.attention -or
            -not $summary.precision.gemm -or $summary.seed -ne $params.seed -or
            $summary.backend -ne $Backend -or $summary.vulkan_precise -ne ($Backend -eq "vulkan")) {
        throw "Incomplete trace or unexpected execution plan in $Directory"
    }
    if ($ExactSteps) {
        for ($i = 1; $i -le $params.steps; $i++) {
            $a = (Get-FileHash -LiteralPath "$ref/step$i.bin").Hash
            $b = (Get-FileHash -LiteralPath "$Directory/trace/step$i.bin").Hash
            if ($a -ne $b) { throw "Latent bytes differ at step $i in $Directory" }
        }
    }
}

$root = (New-Item -ItemType Directory $Out).FullName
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
    $zipHash = (Get-FileHash -LiteralPath $files[0].FullName -Algorithm SHA256).Hash
    "$zipHash  $($files[0].Name)" | Add-Content -LiteralPath "$root/SHA256SUMS.txt" -Encoding ascii
    Expand-Archive -LiteralPath $files[0].FullName -DestinationPath $path
    foreach ($file in "LICENSE","README.md","THIRD_PARTY.md","CHANGELOG.md","ROADMAP.md",
                        "docs/architecture.md","docs/forge-precision.md","licenses/dependencies.txt") {
        if (-not (Test-Path -LiteralPath "$path/$file" -PathType Leaf)) {
            throw "Missing $file in $flavor"
        }
    }
    $payload = @(Get-ChildItem -LiteralPath $path -Recurse -File -Force)
    if (@($payload | Where-Object Extension -EQ ".exe").Count -ne 1 -or
            $payload.Extension -match '^\.(dll|pyc?|ptx|cubin|bin|so|safetensors|gguf|ckpt|png|jpg|webp)$') {
        throw "Unexpected runtime, model or image in $flavor"
    }
    $exe = "$path/anima-cli.exe"
    $digest = (Get-FileHash -LiteralPath $exe).Hash
    if ((Get-Content "$path/SHA256SUMS.txt" -Raw).Trim() -ne "$digest  anima-cli.exe") {
        throw "Binary checksum mismatch in $flavor"
    }
    $backends = @(if ($flavor -eq "dual") { "cuda","vulkan" } else { $flavor })
    $libraries = if ($flavor -ne "vulkan") { $libs } else { "" }
    $enumerate = New-IsolatedPackageProcess $path $libraries
    $enumerate.ArgumentList.Add("devices")
    $proc = [Diagnostics.Process]::Start($enumerate)
    try {
        $stdout = $proc.StandardOutput.ReadToEndAsync()
        $stderr = $proc.StandardError.ReadToEndAsync()
        $proc.WaitForExit()
        $devices = $stdout.GetAwaiter().GetResult()
        $devices | Set-Content -LiteralPath "$root/$flavor-devices.txt"
        $stderr.GetAwaiter().GetResult() | Set-Content -LiteralPath "$root/$flavor-devices.log"
        $reported = @([regex]::Matches($devices, '(?m)^(cuda|vulkan):[0-9]+ ') |
            ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique)
        if ($proc.ExitCode -ne 0 -or -not $reported.Count -or (Compare-Object $backends $reported)) {
            throw "Unexpected device list for $flavor. See $root/$flavor-devices.log"
        }
    } finally {
        $proc.Dispose()
    }
    foreach ($backend in $backends) {
        $d = (New-Item -ItemType Directory -Path "$root/$flavor-$backend").FullName
        $libraries = if ($backend -eq "cuda") { $libs } else { "" }
        $info = New-IsolatedPackageProcess $path $libraries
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
        Assert-PrecisePackageReport $d $backend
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
