#requires -Version 7.0
# Windows x64 package build and offline archive audit. No executable is launched
# during verification. Run check-package.ps1 separately for device/inference QA.
#
# ./tools/package-all.ps1 -Output artifacts/packages-new
# ./tools/package-all.ps1 -Output artifacts/mp/packages-a62 -VerifyOnly -Commit df51122
# -VerifyOnly prints the audit without writing anything. By default it compares
# the original package.ps1 staging trees. -Extracted can instead point to the
# directory containing dual/, cuda/ and vulkan/ from check-package.ps1.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$Output,
    [switch]$VerifyOnly,
    [ValidatePattern('^[0-9a-f]{7,40}$')][string]$Commit,
    [string]$Extracted,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$interpreter = (Get-Command $Python -CommandType Application -TotalCount 1 -ErrorAction Stop).Source
if (($Commit -or $Extracted) -and !$VerifyOnly) { throw 'Use -Commit and -Extracted only with -VerifyOnly' }
$trees = if ($Extracted) { (Resolve-Path -LiteralPath $Extracted).ProviderPath } else { '-' }

function Assert-FrozenTree([string]$Expected, [string[]]$Paths) {
    $current = git --no-optional-locks rev-parse --verify HEAD
    if ($LASTEXITCODE -ne 0 -or $current -cne $Expected) { throw 'HEAD changed during packaging' }
    $dirty = git --no-optional-locks status --porcelain --untracked-files=all -- @Paths
    if ($LASTEXITCODE -ne 0 -or $dirty) { throw "Packaging requires a clean tree. $dirty" }
}

# Python's standard zipfile reader independently checks the PowerShell ZIPs,
# including CRCs. Use -I -B and stdin so the historical archive stays read-only.
$audit = @'
import hashlib
import json
import re
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

root, requested, expanded = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
prefix = "AnimaRust/"
flavors = ("cuda", "dual", "vulkan")
common = {"LICENSE", "README.md", "THIRD_PARTY.md", "CHANGELOG.md", "ROADMAP.md"}
executable, sums = "anima-cli.exe", "SHA256SUMS.txt"
dependencies = "licenses/dependencies.txt"
forbidden = set(("dll pyd pyc pyo so dylib lib pdb obj ptx cubin fatbin spv bin safetensors "
                 "gguf ckpt pt pth npy npz onnx png jpg jpeg webp bmp gif zip 7z log").split())
excluded = {".git", ".env", ".venv", "__pycache__", "artifacts", "models", "target", "output"}


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args])


def sha(data):
    return hashlib.sha256(data).hexdigest().upper()


def blob_id(content):
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def regular(path):
    attrs = path.lstat()
    require(not path.is_symlink() and not getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            f"Link or reparse point: {path}")
    return attrs.st_mode


def unzip(path, source=False):
    require(stat.S_ISREG(regular(path)), f"Not a regular file: {path}")
    payload, seen = {}, set()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            name = member.filename
            key = name.rstrip("/").casefold()
            parts = key.split("/")
            require(name == member.orig_filename and "\\" not in name and ":" not in name
                    and all(p and p not in excluded and not p.endswith((" ", ".")) for p in parts)
                    and key not in seen and not stat.S_ISLNK(member.external_attr >> 16)
                    and not member.external_attr & stat.FILE_ATTRIBUTE_REPARSE_POINT, f"Unsafe or duplicate path: {name}")
            seen.add(key)
            # Reading to EOF checks the ZIP member's CRC, including empty directories.
            data = archive.read(member)
            require(len(data) == member.file_size, f"Truncated member: {name}")
            if source:
                require(name.startswith(prefix), f"Wrong source prefix: {name}")
                name = name[len(prefix):]
            if member.is_dir():
                require(not data, f"Nonempty directory entry: {name}")
                continue
            suffix = Path(name).suffix.lower().lstrip(".")
            require(suffix not in forbidden and (suffix != "exe" or (not source and name == executable))
                    and (source or suffix not in {"py", "ps1", "bat", "cmd", "sh", "js"}),
                    f"Forbidden payload: {name}")
            payload[name] = data
        return payload, archive.comment.decode("ascii")


def verify_sources(source, commit):
    blobs = {}
    for item in git("ls-tree", "-rz", commit).split(b"\0")[:-1]:
        meta, name = item.split(b"\t", 1)
        mode, kind, oid = meta.split()
        require(kind == b"blob" and mode in (b"100644", b"100755"), f"Unexpected Git entry: {name}")
        blobs[name.decode("utf-8")] = oid.decode("ascii")
    require(source.keys() == blobs.keys(), f"Source paths differ: {source.keys() ^ blobs.keys()}")
    for name, data in source.items():
        # git archive may apply core.autocrlf to text. Binary blobs must match exactly.
        if blob_id(data) != blobs[name]:
            require(b"\0" not in data and blob_id(data.replace(b"\r\n", b"\n")) == blobs[name],
                    f"Content differs from frozen Git blob: {name}")


def verify_tree(directory, files):
    require(stat.S_ISDIR(regular(directory)), f"Missing extracted tree: {directory}")
    found = set()
    for path in directory.rglob("*"):
        mode = regular(path)
        if stat.S_ISDIR(mode):
            continue
        key = path.relative_to(directory).as_posix()
        require(stat.S_ISREG(mode) and key in files and path.read_bytes() == files[key],
                f"Unexpected or changed extracted file: {path}")
        found.add(key)
    require(found == files.keys(), f"Missing extracted files in {directory}: {files.keys() - found}")


def verify_runtime(files, shared, locked):
    required = common | {executable, sums, dependencies, "licenses/Apache-2.0.txt",
                         "licenses/avx_mathfun.txt", "docs/architecture.md"}
    require(all(files.get(name) for name in required), f"Missing or empty runtime files: {required - files.keys()}")
    for name in shared:
        require(name in files and files[name].replace(b"\r\n", b"\n") == source[name].replace(b"\r\n", b"\n"),
                f"Missing or changed source documentation: {name}")
    lines = files[dependencies].decode("utf-8-sig").splitlines()
    packages = set()
    for line in lines:
        parts = line.split("   ", 2)
        require(len(parts) == 3 and parts[1].strip() and parts[0] in locked and parts[0] not in packages,
                f"Invalid dependency license: {line}")
        packages.add(parts[0])
    copies = set()
    for name in files.keys() - shared - {executable, sums, dependencies}:
        match = re.fullmatch(r"licenses/([^/]+)/(?:LICENSE|LICENCE|COPYING|NOTICE|COPYRIGHT)[^/]*", name, re.I)
        require(match and match[1] in packages and files[name], f"Unexpected runtime member: {name}")
        copies.add(match[1])
    # These two published crates expose SPDX metadata but ship no license file.
    metadata_only = {"glslang-0.9.1", "glslang-sys-0.9.2+e1b562a"}
    require(copies and packages - copies <= metadata_only, f"Missing license copies: {packages - copies}")
    binary = files[executable]
    offset = int.from_bytes(binary[60:64], "little")
    require(binary.startswith(b"MZ") and binary[offset:offset+6] == b"PE\0\0\x64\x86", "Expected x64 PE")
    digest = sha(binary)
    require(files[sums].decode("ascii").splitlines() == [f"{digest}  {executable}"], "EXE checksum mismatch")
    return digest


archives = {p.name: p for p in root.iterdir() if p.suffix.lower() == ".zip"}
sources = [p for p in archives.values() if "-source-" in p.name]
require(len(archives) == 4 and len(sources) == 1, "Expected one source and three Windows ZIPs")
src = sources[0]
source, commit = unzip(src, source=True)
require(re.fullmatch("[0-9a-f]{40}", commit) and (requested == "-" or commit.startswith(requested))
        and git("cat-file", "-t", commit).strip() == b"commit", "Wrong or unknown ZIP commit")
verify_sources(source, commit)
version = re.search(r'(?m)^version\s*=\s*"([0-9A-Za-z.+-]+)"', source["crates/anima-cli/Cargo.toml"].decode())[1]
label = "AnimaRust-" + version
require(src.name == f"{label}-source-{commit[:7]}.zip", "Wrong source ZIP name")
shared = common | {n for n in source if n.startswith(("licenses/", "docs/"))}
# The Windows graph is a subset of Cargo.lock, which also includes other targets.
lockfile = source["Cargo.lock"].decode().replace("\r\n", "\n")
pattern = r'(?m)^\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"\nsource = "'
locked = {name + "-" + v for name, v in re.findall(pattern, lockfile)}
result = {}
for name, path in sorted(archives.items()):
    result[name] = {"bytes": path.stat().st_size, "sha256": sha(path.read_bytes())}
expected = sorted(f"{item['sha256']}  {name}" for name, item in result.items())
require(sorted((root / sums).read_text("ascii").splitlines()) == expected, "Archive SHA256SUMS mismatch")
result[src.name].update(files=len(source), commit=commit)

resources = None
for flavor in flavors:
    label_win = f"{label}-win-x64-{flavor}"
    name = label_win + ".zip"
    require(name in archives, f"Missing archive: {name}")
    files, _ = unzip(archives[name])
    if expanded == "-":
        stages = list(root.glob(label_win + "-*"))
        require(len(stages) == 1, f"Expected one staging tree for {flavor}, or specify -Extracted")
        directory = stages[0]
    else:
        directory = Path(expanded) / flavor
    verify_tree(directory, files)
    result[name].update(files=len(files), exe_sha256=verify_runtime(files, shared, locked))
    content = {k: sha(v) for k, v in files.items() if k not in (sums, executable)}
    require(resources is None or resources == content, f"Different docs/licenses in {name}")
    resources = content
require(len({v["exe_sha256"] for v in result.values() if "exe_sha256" in v}) == 3, "Duplicate EXEs")
record = root / "audit-pack.json"
if record.exists():
    require(json.loads(record.read_bytes()) == result, "Existing audit does not match the archives")
print(json.dumps(result, indent=2))
'@

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if ($VerifyOnly) {
        $frozen = if ($Commit) { $Commit.ToLowerInvariant() } else { '-' }
    } else {
        if (Test-Path -LiteralPath $root) { throw 'Choose a new output directory' }
        if ([Management.Automation.WildcardPattern]::ContainsWildcardCharacters($root)) {
            throw 'package.ps1 requires an output path without wildcard characters'
        }
        $frozen = git rev-parse --verify HEAD
        if ($LASTEXITCODE -ne 0 -or $frozen -cnotmatch '^[a-f0-9]{40}$') { throw 'Cannot resolve HEAD' }
        Assert-FrozenTree $frozen @('.')
        # Only the brand new output may be untracked during the builds.
        $paths = @('.')
        $relative = [IO.Path]::GetRelativePath($PWD.Path, $root).Replace('\', '/')
        if (![IO.Path]::IsPathRooted($relative) -and !$relative.StartsWith('../')) {
            $paths += ":(exclude,literal)$relative"
        }
        [void](New-Item -ItemType Directory -Path $root)
        foreach ($flavor in 'dual','cuda','vulkan') {
            Assert-FrozenTree $frozen $paths
            if (Get-ChildItem -LiteralPath $root -Filter "*-win-x64-$flavor.zip") {
                throw "Archive already exists for $flavor"
            }
            & "$PSScriptRoot/package.ps1" -Flavor $flavor -Output $root | Out-Host
            if ($LASTEXITCODE -ne 0) { throw "Packaging failed for $flavor" }
        }
        Assert-FrozenTree $frozen $paths
        $dual = @(Get-ChildItem -LiteralPath $root -File -Filter '*-win-x64-dual.zip')
        if ($dual.Count -ne 1) { throw 'Missing or duplicate dual archive' }
        $label = $dual[0].Name -creplace '-win-x64-dual\.zip$', ''
        $source = Join-Path $root "$label-source-$($frozen.Substring(0,7)).zip"
        if (Test-Path -LiteralPath $source) { throw 'Source archive already exists' }
        git archive --format=zip --prefix=AnimaRust/ "--output=$source" $frozen
        if ($LASTEXITCODE -ne 0) { throw 'git archive failed' }
        $archives = Get-ChildItem -LiteralPath $root -File -Filter '*.zip' | Sort-Object Name
        $archives | ForEach-Object {
            "$((Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash)  $($_.Name)"
        } | Out-File -LiteralPath "$root/SHA256SUMS.txt" -Encoding ascii -NoClobber
    }
    $result = $audit | & $interpreter -I -B - $root $frozen $trees
    if ($LASTEXITCODE -ne 0 -or !$result) { throw 'Offline package audit failed' }
    if (!$VerifyOnly) {
        Assert-FrozenTree $frozen $paths
        $result | Out-File -LiteralPath "$root/audit-pack.json" -Encoding ascii -NoClobber
    }
    $result
} finally {
    Pop-Location
}
