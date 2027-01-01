# PowerShell 7. Read original Forge model paths from locally generated manifests.
param([string]$Exe="target/release/anima-cli.exe",
      [string]$Root="artifacts", [string]$Out="artifacts/matrix",
      [string[]]$Backends=@("cuda","vulkan"),
      [string[]]$Cases=@("standard","29","8","standard_lora","29_lora","8_lora"))
$ErrorActionPreference="Stop"
$failed=@()
foreach ($backend in $Backends) {
    foreach ($case in $Cases) {
        $id=$case.Replace("standard","")
        $ref=Join-Path $Root "reference$id"
        $params=(Get-Content "$ref/manifest.json" -Raw | ConvertFrom-Json).args
        $dst=Join-Path $Out "$backend$id"
        if (Test-Path -LiteralPath $dst) { throw "Choose a new case directory. Already exists at $dst" }
        [void](New-Item -ItemType Directory -Path $dst)
        $flags=@("validate","--precision","precise","--model",$params.model,"--backend",$backend,"--prompt",$params.prompt,
             "--negative",$params.negative,"--width",$params.width,"--height",$params.height,
             "--steps",$params.steps,"--cfg",$params.cfg,"--seed",$params.seed,"--shift",$params.shift,
             "--noise","$ref/noise.bin","--dump","$dst/trace","--output","$dst/result.png",
             "--reference",$ref)
        if ($params.text_encoder -ne $params.model) { $flags+=@("--text-encoder",$params.text_encoder) }
        if ($params.vae -ne $params.model) { $flags+=@("--vae",$params.vae) }
        if ($params.sampler) { $flags+=@("--sampler",$params.sampler) }
        if ($params.scheduler) { $flags+=@("--scheduler",$params.scheduler) }
        if ($params.rng -eq "nv") { $flags+="--nv-rng" }
        foreach ($spec in $params.lora) {
            $flags+=@("--lora",$spec)
        }
        & $Exe @flags 1> "$dst/report.jsonl" 2> "$dst/progress.log"
        $status=$LASTEXITCODE
        if ($status -ne 0) { $failed+=$dst }
        Write-Output "$dst exit $status"
    }
}
if ($failed.Count) { throw "Failed validation in $failed" }
