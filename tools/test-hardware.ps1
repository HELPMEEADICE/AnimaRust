# Run from the workspace root with PowerShell 7. Cargo runs each suite in its
# crate directory, so resolve all user-supplied paths before starting it.
param(
    [Parameter(Mandatory)][string]$Models,
    [Parameter(Mandatory)][string]$Gguf,
    [Parameter(Mandatory)][string]$Fp8,
    [Parameter(Mandatory)][string]$Lora,
    [Parameter(Mandatory)][string]$Lora2
)
$ErrorActionPreference = 'Stop'
$paths = @{
    ANIMA_MODELS = $Models
    ANIMA_MODEL = Join-Path $Models 'Stable-diffusion/anima-base-v1.0.safetensors'
    ANIMA_TEXT = Join-Path $Models 'text_encoder/qwen_3_06b_base.safetensors'
    ANIMA_VAE = Join-Path $Models 'VAE/qwen_image_vae.safetensors'
    ANIMA_LORA = $Lora
    ANIMA_LORA2 = $Lora2
    ANIMA_GGUF = $Gguf
    ANIMA_FP8 = $Fp8
}
$previous = @{}
try {
    foreach ($key in $paths.Keys) {
        $absolute = (Resolve-Path -LiteralPath $paths[$key]).ProviderPath
        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $absolute)
    }
    cargo test --release --locked --workspace -- --ignored --test-threads 1
    if ($LASTEXITCODE) { throw "Real-device tests failed (exit $LASTEXITCODE)" }
} finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key])
    }
}
