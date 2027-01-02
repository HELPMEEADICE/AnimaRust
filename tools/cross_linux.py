"""Build isolated Linux CLI binaries on a Windows or Linux host with Zig cc.

Run with Python -I -B. The native binaries have no Python dependency. Output
is a local build and ELF audit, not a distribution or a Linux device test.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MACHINES = {"x86_64": (62, "/lib64/ld-linux-x86-64.so.2"),
            "aarch64": (183, "/lib/ld-linux-aarch64.so.1")}
FLAVORS = {"vulkan": "vulkan", "cuda": "cuda", "dual": "cuda,vulkan"}
LINKER = """
use std::{env, process::Command};
fn main() {
    let args = env::args_os().skip(1)
        .filter(|x| x != "-fuse-ld=lld" && x != "-Wl,-O1");
    let status = Command::new(env::var_os("ANIMA_ZIG").expect("zig"))
        .args(["cc", "-target", &env::var("ANIMA_ZIG_TARGET").unwrap()])
        .args(args).status().unwrap();
    std::process::exit(status.code().unwrap_or(1));
}
"""


def check_elf(data, info, arch, flavor):
    machine, interpreter = MACHINES[arch]
    if (len(data) < 64 or data[:7] != b"\x7fELF\x02\x01\x01"
            or struct.unpack_from("<HH", data, 16) != (3, machine)):
        raise ValueError(f"Expected a little-endian Linux PIE for {arch}")
    if re.findall(r"Requesting program interpreter: ([^\]]+)", info) != [interpreter]:
        raise ValueError("Wrong or missing ELF interpreter")
    needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", info)
    allowed = {"libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "libgcc_s.so.1",
               "librt.so.1", Path(interpreter).name}
    if "libc.so.6" not in needed or set(needed) - allowed or re.search(r"\((?:RPATH|RUNPATH)\)", info):
        raise ValueError(f"Unexpected linked libraries or search paths {needed}")
    if (b"libvulkan.so" in data) != (flavor in ("dual", "vulkan")):
        raise ValueError("Unexpected Vulkan loader marker")
    targets = {str(s): data.count(f".target sm_{s}".encode()) for s in (75, 80, 89)}
    cuda = flavor in ("dual", "cuda")
    if not all(bool(n) == cuda for n in targets.values()):
        raise ValueError(f"Unexpected embedded PTX targets {targets}")
    # cudarc constructs the driver filename at runtime. Check the symbol names.
    if any((symbol in data) != cuda for symbol in (b"cuInit", b"cublasLtMatmul")):
        raise ValueError("Unexpected CUDA driver or cuBLASLt symbol")
    return dict(arch=arch, flavor=flavor, interpreter=interpreter, needed=needed, ptx_markers=targets,
                sha256=hashlib.sha256(data).hexdigest(), size=len(data), device_tested=False)


def inspect(path, arch, flavor, readelf):
    info = subprocess.check_output([readelf, "-W", "-l", "-d", str(path)],
                                   env=dict(os.environ, LC_ALL="C"), encoding="utf-8")
    return check_elf(path.read_bytes(), info, arch, flavor)


def build(out, zig, readelf, jobs):
    # Each invocation gets its own target and driver cache. In particular
    # sibling Git worktrees must not reuse unversioned release executables.
    out.mkdir(parents=True, exist_ok=False)
    tmp = out / "work"
    tmp.mkdir()
    env = dict(os.environ, TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp),
               CARGO_TARGET_DIR=str(tmp / "target"), CUDA_CACHE_PATH=str(tmp / "cuda"),
               ZIG_GLOBAL_CACHE_DIR=str(tmp / "global"), ZIG_LOCAL_CACHE_DIR=str(tmp / "local"),
               ANIMA_ZIG=zig)
    exe = tmp / ("linker.exe" if os.name == "nt" else "linker")
    wrapper = tmp / "linker.rs"
    wrapper.write_text(LINKER, encoding="utf-8")
    subprocess.run(["rustc", "--edition=2024", str(wrapper), "-o", str(exe)], env=env, cwd=tmp, check=True)
    report = {}
    for arch in MACHINES:
        triple = arch + "-unknown-linux-gnu"
        env["CARGO_TARGET_" + triple.upper().replace("-", "_") + "_LINKER"] = str(exe)
        env["ANIMA_ZIG_TARGET"] = arch + "-linux-gnu.2.31"
        for flavor, features in FLAVORS.items():
            target = out / f"anima-cli-{arch}-{flavor}"
            cmd = ["cargo", "build", "--release", "--locked", "--target", triple,
                   "-p", "anima-cli", "--no-default-features", "--features", features]
            if jobs:
                cmd += ["--jobs", str(jobs)]
            if flavor == "vulkan":
                env.pop("ANIMA_EMBED_PTX", None)
            else:
                env["ANIMA_EMBED_PTX"] = "1"
            print(target.name, flush=True)
            with target.with_suffix(".log").open("xb") as log:
                subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            shutil.copy(tmp / "target" / triple / "release/anima-cli", target)
            report[target.name] = inspect(target, arch, flavor, readelf)
    with (out / "audit.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--zig", default="zig")
    p.add_argument("--readelf", default="readelf")
    p.add_argument("--jobs", type=int)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    out = args.out.resolve()
    readelf = shutil.which(args.readelf)
    if not readelf or (args.jobs is not None and args.jobs < 1):
        p.error("Require GNU readelf and a positive job count")
    if args.verify_only:
        previous = json.loads((out / "audit.json").read_bytes())
        current = {}
        for arch in MACHINES:
            for flavor in FLAVORS:
                path = out / f"anima-cli-{arch}-{flavor}"
                current[path.name] = inspect(path, arch, flavor, readelf)
        if current != previous:
            raise SystemExit("ELF audit mismatch")
    else:
        zig = shutil.which(args.zig)
        if not zig or out.exists():
            p.error("Require Zig and a fresh output directory")
        build(out, str(Path(zig).resolve()), readelf, args.jobs)
    print("Six Linux binaries verified offline. Linux execution is untested.")


if __name__ == "__main__":
    main()
