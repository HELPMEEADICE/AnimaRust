# PowerShell 7. Unpack locally produced archives and test the extracted CLI.
# Only the benchmark artifacts directory gets links to the installed DLLs.
# -SageReference (28 blocks) and -Sage40Reference (40 blocks) independently
# exercise default Auto on both CUDA packages. All 55 / 67 root traces of
# the 12-step SM89 captures must match even without -ExactSteps.
param([Parameter(Mandatory)][string]$Packages,
      [Parameter(Mandatory)][string]$Reference,
      [Parameter(Mandatory)][string]$Out,
      [string]$CudaBin="$env:CUDA_PATH/bin",
      [switch]$ExactSteps,
      [string]$SageReference,
      [string]$Sage40Reference,
      [string]$SageInt8Reference)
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
$commonNodes = @("noise","rope","attn","vae","rgb","pred","neg_pred","cond","neg_cond",
                 "text","neg_text","qwen_ids","neg_qwen_ids","t5_ids","neg_t5_ids")
$required = $commonNodes
for ($i = 0; $i -lt $depth; $i++) { $required += "block$i" }
for ($i = 1; $i -le $params.steps; $i++) { $required += "step$i" }
if (Compare-Object $required $expected -CaseSensitive) { throw "Missing or unexpected reference nodes" }

function Get-SagePackageReference([string]$Directory, [ValidateSet("28","40")][int]$Blocks = 28,
                                  [switch]$ConvRot) {
    $path = (Resolve-Path -LiteralPath $Directory).ProviderPath
    $meta = Get-Content -LiteralPath "$path/manifest.json" -Raw | ConvertFrom-Json
    $a = $meta.args
    if ($meta.engine -cne "Anima" -or ($meta.sm -join ".") -ne "8.9" -or
            $meta.profile -cne "default" -or $a.profile -cne "default" -or
            $meta.attention.dit -cne "attention_sage" -or
            $meta.attention.qwen -cne "attention_pytorch" -or
            $meta.attention.vae -cne "pytorch_attention_vae") {
        throw "Expected a default SM89 Forge Sage capture"
    }
    foreach ($part in "dit","text","vae") {
        $types = $meta.precision.$part
        $packed = $meta.packed_parameters.$part
        if (($types.PSObject.Properties.Name -join ",") -cne "torch.bfloat16" -or
                $types.'torch.bfloat16' -le 0 -or $null -eq $packed) {
            throw "Expected BF16 Forge $part metadata"
        }
        if ($ConvRot -and $part -eq "dit") {
            $count = $packed.TensorWiseINT8Layout
            if ($Blocks -ne 40 -or ($packed.PSObject.Properties.Name -join ",") -cne "TensorWiseINT8Layout" -or
                    ($count -isnot [long] -and $count -isnot [int]) -or $count -ne 640 -or
                    $a.sampler -cne "dpmpp-2m" -or $a.scheduler -cne "normal" -or
                    $a.seed -ne 1234 -or $a.cfg -ne 4 -or $a.shift -ne 1) {
                throw "Expected a 40-block ConvRot256 DPM++ 2M reference"
            }
            # The manifest hashes packed RGB8. The trace stores HWC float32.
            if ($meta.rgb_sha256 -cne "03ac308d8c78a5a111a3350d340fe23d17900a866a7860df128df9d466559f5e" -or
                    (Get-FileHash -LiteralPath "$path/rgb.bin").Hash -ne "98da09bd728d0e9aba382a939cfdbd4057f67b2a3a707216c5ead920cf3d53a9") {
                throw "Expected the original A86 Forge RGB"
            }
        } elseif ($packed.PSObject.Properties.Name) {
            throw "Unexpected packed Forge $part weights"
        }
    }
    # Forge counts the adapter with text and excludes the position buffers.
    $expectedParameters = if ($Blocks -eq 40) { 2786883584L } else { 1956405248L }
    $parameters = $meta.precision.dit.'torch.bfloat16'
    if (($parameters -isnot [long] -and $parameters -isnot [int]) -or $parameters -ne $expectedParameters) {
        throw "Expected $expectedParameters BF16 DiT parameters for a $Blocks-block Sage reference in $path"
    }
    if ($a.width -ne 512 -or $a.height -ne 512 -or $a.steps -ne 12 -or
            $a.serial -isnot [bool] -or $a.serial -or $a.cfg -le 1 -or $a.shift -le 0 -or
            $meta.rng -cne "CPU" -or $a.rng -cne "cpu" -or $null -eq $a.seed -or
            $meta.step_inputs_sha256 -or $a.noise -or $a.latent -or $a.benchmark -or
            $a.lora.Count -or $a.prompt -match "<lora:" -or $a.negative -match "<lora:" -or
            $meta.lora_merges.PSObject.Properties.Name -or
            $meta.cfg_batches.Count -ne $a.steps -or $meta.models.Count -ne 3 -or
            $meta.models[0] -cne $a.model -or $meta.models[1] -cne $a.text_encoder -or
            $meta.models[2] -cne $a.vae) {
        throw "Expected seeded 512x512, 12-step batched Forge sampling without LoRA or injected tensors"
    }
    foreach ($batch in $meta.cfg_batches) {
        if (($batch -join ",") -notin "0,1","1,0") { throw "Invalid Sage CFG batch" }
    }
    # Only the root trace belongs to the CLI. diag/block and diag/sage are
    # independent operator probes, even when their names overlap these stages.
    $names = $commonNodes + @(0..($Blocks - 1) | ForEach-Object { "block$_" }) +
             @(1..12 | ForEach-Object { "step$_" })
    $stages = @($meta.shapes.PSObject.Properties.Name)
    $files = @(Get-ChildItem -LiteralPath $path -File -Filter "*.bin" -Force | ForEach-Object BaseName)
    if ($stages.Count -ne $names.Count -or $files.Count -ne $names.Count -or
            (Compare-Object $names $stages -CaseSensitive) -or (Compare-Object $names $files -CaseSensitive)) {
        throw "Expected exactly $($names.Count) root stages for a $Blocks-block Sage reference in $path"
    }
    $digests = @{}
    foreach ($name in $stages) {
        # The public trace widens BF16 to little-endian FP32, including RGB.
        $size = 4L
        foreach ($dim in $meta.shapes.$name) {
            if ($dim -lt 1) { throw "Invalid Sage shape for $name" }
            $size *= $dim
        }
        $file = Get-Item -LiteralPath "$path/$name.bin"
        if ($size -ne $file.Length) { throw "Invalid Sage reference length for $name" }
        $digests[$name] = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    }
    return [pscustomobject]@{ Manifest = $meta; Stages = $stages; Digests = $digests; DitBlocks = $Blocks
                            ConvRot = [bool]$ConvRot }
}

function New-IsolatedPackageProcess([string]$Path, [string]$LibraryPath) {
    $info = [Diagnostics.ProcessStartInfo]::new("$Path/anima-cli.exe")
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.WorkingDirectory = $Path
    $info.RedirectStandardError = $true
    $info.RedirectStandardOutput = $true
    foreach ($key in @($info.Environment.Keys)) {
        if ($key -match "^(CUDA|NVRTC|PYTHON|VIRTUAL_ENV|CONDA|ANIMA)") {
            [void]$info.Environment.Remove($key)
        }
    }
    $info.Environment["PATH"] = "$env:SystemRoot/System32;$env:SystemRoot"
    if ($LibraryPath) {
        $info.Environment["PATH"] += ";$LibraryPath"
        # Keep driver JIT output local to this run, outside the extracted ZIP.
        $info.Environment["CUDA_CACHE_PATH"] = $driverCache
    }
    return $info
}

function Assert-SagePackageReport([string]$Directory, $Case) {
    $records = @(Get-Content -LiteralPath "$Directory/report.jsonl" |
        Where-Object { $_.Trim() } | ConvertFrom-Json)
    $job = $records[0]
    $plan = $job.precision
    if ($records.Count -ne 1 -or $job.backend -cne "cuda" -or $job.device_name -cne $Case.Manifest.gpu -or
            $job.memory -cne "High" -or $job.cfg_batch -ne 2 -or $job.seed -ne $Case.Manifest.args.seed -or
            $job.steps_s.Count -ne $Case.Manifest.args.steps -or $plan.mode -cne "auto" -or
            $plan.dit -cne "bf16" -or $plan.text -cne "fp32-dense" -or $plan.residual -cne "bf16" -or
            $plan.sampler -cne "fp32" -or ($plan.resolution -join "x") -ne "512x512" -or
            $plan.condition_rows -ne 512 -or "fallback" -notin $plan.PSObject.Properties.Name -or
            $null -ne $plan.fallback -or $plan.attention -cnotmatch "SageAttention.*SM89.*INT8.*E4M3FN" -or
            $plan.vae -cnotmatch "BF16.*FP32" -or
            $plan.vae_attention -cnotmatch "BF16.*FP32") {
        throw "Unexpected Sage execution plan in $Directory"
    }
    if ($Case.ConvRot) {
        if ($plan.quantization -cnotmatch "^ConvRot256 W8A8" -or $plan.gemm -cnotmatch "40 blocks with INT32 accumulation" -or
                $plan.gemm_plan -cnotmatch "dp4a.*cuBLASLt INT8 TN" -or $plan.experimental -isnot [bool] -or !$plan.experimental) {
            throw "Unexpected W8A8 execution plan in $Directory"
        }
    } elseif ($plan.gemm -cnotmatch "cuBLASLt.*BF16.*FP32") {
        throw "Unexpected dense Sage GEMM in $Directory"
    }
    foreach ($key in "sage","accelerated_bf16","source_text_weights","quantized") {
        if ($plan.$key -isnot [bool] -or $plan.$key -ne ($key -ne "quantized" -or $Case.ConvRot)) {
            throw "Unexpected Auto Sage field $key in $Directory"
        }
    }
    # Only the original 28-block CLI predates the dit_blocks field.
    if ($Case.DitBlocks -eq 40 -or "dit_blocks" -in $plan.PSObject.Properties.Name) {
        if ("dit_blocks" -cnotin $plan.PSObject.Properties.Name -or
                ($plan.dit_blocks -isnot [long] -and $plan.dit_blocks -isnot [int]) -or
                $plan.dit_blocks -ne $Case.DitBlocks) {
            throw "Expected precision.dit_blocks=$($Case.DitBlocks) in $Directory"
        }
    }
    $files = @(Get-ChildItem -LiteralPath "$Directory/trace" -File -Filter "*.bin" -Force |
        ForEach-Object BaseName)
    if ($files.Count -ne $Case.Stages.Count -or (Compare-Object $Case.Stages $files -CaseSensitive)) {
        throw "Incomplete or unexpected Sage trace in $Directory"
    }
    $rows = foreach ($stage in $Case.Stages) {
        $actual = (Get-FileHash -LiteralPath "$Directory/trace/$stage.bin" -Algorithm SHA256).Hash
        $original = $Case.Digests[$stage]
        [pscustomobject]@{ stage = $stage; reference = $original; actual = $actual; exact = $actual -eq $original }
    }
    $rows | Export-Csv -LiteralPath "$Directory/nodes.csv"
    $failed = @($rows | Where-Object { -not $_.exact } | ForEach-Object stage)
    if ($failed.Count) { throw "Sage byte mismatches in $Directory at $($failed -join ', ')" }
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

$sageCases = [ordered]@{}
if ($SageReference) { $sageCases["cuda-sage"] = Get-SagePackageReference $SageReference 28 }
if ($Sage40Reference) { $sageCases["cuda-sage40"] = Get-SagePackageReference $Sage40Reference 40 }
if ($SageInt8Reference) { $sageCases["cuda-sage-int8"] = Get-SagePackageReference $SageInt8Reference 40 -ConvRot }
$root = (New-Item -ItemType Directory $Out).FullName
$driverCache = (New-Item -ItemType Directory "$root/driver-cache").FullName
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
    $checks = $backends
    if ($flavor -ne "vulkan") { $checks += @($sageCases.Keys) }
    foreach ($check in $checks) {
        $sageCase = $sageCases[$check]
        $sage = $null -ne $sageCase
        $backend = if ($sage) { "cuda" } else { $check }
        $d = (New-Item -ItemType Directory -Path "$root/$flavor-$check").FullName
        $libraries = if ($backend -eq "cuda") { $libs } else { "" }
        $info = New-IsolatedPackageProcess $path $libraries
        $flags = @("validate","--backend",$backend,"--dump","$d/trace","--output","$d/result.png")
        if ($sage) {
            # The executable gets only the original seed and request. Exercise
            # dense CLI defaults and opt into W8A8 only for its own capture.
            $settings = $sageCase.Manifest.args
            $flags += @("--memory","high")
            if ($sageCase.ConvRot) { $flags += @("--precision","auto","--attention","sage-int8") }
        } else {
            $settings = $params
            $flags += @("--reference",$ref)
            if ($backend -eq "vulkan") { $flags += "--vulkan-precise" } else { $flags += @("--precision","precise") }
        }
        foreach ($field in "model","text_encoder","vae","prompt","negative","steps","sampler",
                           "scheduler","width","height","shift","cfg","seed") {
            $flags += @(("--"+$field.Replace("_","-")),[string]$settings.$field)
        }
        ConvertTo-Json -InputObject $flags | Set-Content -LiteralPath "$d/launch.json"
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
        $stdout.GetAwaiter().GetResult() | Set-Content -LiteralPath "$d/report.jsonl"
        $stderr.GetAwaiter().GetResult() | Set-Content -LiteralPath "$d/progress.log"
        $modules | Sort-Object | Set-Content -LiteralPath "$d/modules.txt"
        $exit = $proc.ExitCode
        $proc.Dispose()
        if ($exit -ne 0) { throw "$flavor-$check exited with $exit. See $d/progress.log" }
        if ($modules -match "^(nvrtc|python|torch|libtorch|onnxruntime)") {
            throw "Unexpected dependency in $flavor-$check"
        }
        if ($backend -eq "vulkan" -and ($modules -match "^cublas")) {
            throw "Unexpected cuBLAS in Vulkan run"
        }
        if ($sage) {
            foreach ($dll in "nvcuda.dll","cublas64_12.dll","cublaslt64_12.dll") {
                if (-not $modules.Contains($dll)) { throw "Missing $dll in $flavor-$check module sample" }
            }
            Assert-SagePackageReport $d $sageCase
        } else {
            Assert-PrecisePackageReport $d $backend
        }
        $png = (Get-FileHash -LiteralPath "$d/result.png").Hash
        if ($flavor -eq "dual") { $hashes[$check] = $png }
        if ($hashes[$check] -ne $png) { throw "Different generated PNGs for $check" }
        $match = if ($sage) { ", $($sageCase.Stages.Count)/$($sageCase.Stages.Count) exact" } else { "" }
        "$flavor $check passed$match, SHA256 $digest, PNG $png"
    }
}
