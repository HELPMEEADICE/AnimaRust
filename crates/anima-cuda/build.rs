//! Embed virtual-architecture PTX for binaries distributed without NVRTC.
#[path = "src/source.rs"]
mod source;
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::{env, fs, path::PathBuf};
fn main() {
    println!("cargo::rustc-check-cfg=cfg(anima_embedded_ptx)");
    println!("cargo::rerun-if-env-changed=ANIMA_EMBED_PTX");
    println!("cargo::rerun-if-changed=../../kernels/cuda");
    println!("cargo::rerun-if-changed=src/source.rs");
    if env::var("ANIMA_EMBED_PTX").as_deref() != Ok("1") {
        return;
    }
    // SAFETY: packaging uses the build host's trusted NVIDIA toolkit.
    assert!(
        unsafe { cudarc::nvrtc::sys::is_culib_present() },
        "ANIMA_EMBED_PTX=1 requires NVRTC on the build host"
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    for arch in ["compute_75", "compute_80"] {
        let ptx = compile_ptx_with_opts(
            source::SOURCE,
            CompileOptions {
                arch: Some(arch),
                ..Default::default()
            },
        )
        .expect("failed to compile built-in CUDA kernels");
        fs::write(out.join(format!("{arch}.ptx")), ptx.to_src()).expect("write PTX");
    }
    println!("cargo::rustc-cfg=anima_embedded_ptx");
}
