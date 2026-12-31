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
        [void](New-Item -ItemType Directory -Force $dst)
        $flags=@("validate","--model",$params.model,"--text-encoder",$params.text_encoder,
             "--vae",$params.vae,"--backend",$backend,"--prompt",$params.prompt,
             "--negative",$params.negative,"--width",$params.width,"--height",$params.height,
             "--steps",$params.steps,"--cfg",$params.cfg,"--seed",$params.seed,"--shift",$params.shift,
             "--noise","$ref/noise.bin","--dump","$dst/trace","--output","$dst/result.png",
             "--reference",$ref)
        if ($id.EndsWith("_lora")) {
            $models=Split-Path (Split-Path $params.model)
            $flags+=@("--lora","$models/Lora/Style/jinchi_style_anima_v1.safetensors:0.6")
        }
        & $Exe @flags 1> "$dst/report.jsonl" 2> "$dst/progress.log"
        $status=$LASTEXITCODE
        if ($status -ne 0) { $failed+=$dst }
        Write-Output "$dst exit $status"
    }
}
if ($failed.Count) { throw "Failed validation in $failed" }
