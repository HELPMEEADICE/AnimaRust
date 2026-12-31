# PowerShell 7, Windows x64. Package the native CLI without any model data.
param([ValidateSet("dual","vulkan","cuda")][string]$Flavor="dual",
      [string]$Output="artifacts/packages", [switch]$RuntimeNvrtc)
$ErrorActionPreference="Stop"
$features=if($Flavor -eq "dual"){"cuda,vulkan"}else{$Flavor}
$previous=$env:ANIMA_EMBED_PTX
try {
    if ($Flavor -ne "vulkan") {
        $env:ANIMA_EMBED_PTX=if ($RuntimeNvrtc) {"0"} else {"1"}
    }
    cargo build --locked --release -p anima-cli --no-default-features --features $features
    if ($LASTEXITCODE -ne 0){throw "cargo build failed"}
} finally {
    $env:ANIMA_EMBED_PTX=$previous
}
$target=(rustc -vV | Select-String '^host: ').Line.Replace("host: ","")
if (-not $target.StartsWith("x86_64-pc-windows-")) { throw "Use an x86_64 Windows host" }
$graph=cargo metadata --locked --format-version 1 --filter-platform $target | ConvertFrom-Json -AsHashtable
if ($LASTEXITCODE -ne 0) { throw "cargo metadata failed" }
$cli=$graph.packages | Where-Object name -EQ anima-cli
$label="AnimaRust-$($cli.version)-win-x64-$Flavor"
[void](New-Item -ItemType Directory -Force $Output)
$path=Join-Path $Output "$label-$([guid]::NewGuid().ToString('N').Substring(0,8))"
[void](New-Item -ItemType Directory $path)
$exe=Join-Path $graph.target_directory 'release/anima-cli.exe'
Copy-Item -LiteralPath $exe -Destination $path
Copy-Item -LiteralPath 'LICENSE','README.md','THIRD_PARTY.md','CHANGELOG.md','ROADMAP.md' -Destination $path
Copy-Item -LiteralPath 'docs','licenses' -Destination $path -Recurse
$components=foreach($pkg in $graph.packages){
    if(!$pkg.source){continue}
    $dir=Split-Path $pkg.manifest_path
    $files=Get-ChildItem -LiteralPath $dir -File | Where-Object Name -Match '^(LICENSE|LICENCE|COPYING|NOTICE|COPYRIGHT)'
    $name="$($pkg.name)-$($pkg.version)"
    if ($files) {
        $dst=New-Item -ItemType Directory -Force "$path/licenses/$name"
        foreach ($file in $files) {Copy-Item -LiteralPath $file.FullName -Destination $dst.FullName}
    }
    "$name   $($pkg.license)   $($pkg.repository)"
}
$components | Set-Content "$path/licenses/dependencies.txt"
$hash=(Get-FileHash "$path/anima-cli.exe").Hash
"$hash  anima-cli.exe" | Set-Content "$path/SHA256SUMS.txt" -Encoding ascii
$zip=Join-Path $Output "$label.zip"
Compress-Archive "$path/*" -DestinationPath $zip -Force
Get-FileHash $zip

