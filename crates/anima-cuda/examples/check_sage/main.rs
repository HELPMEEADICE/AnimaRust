//! Fixed-input SM89 development probe. No inference runtime dependencies.
//! cargo run --release -p anima-cuda --example check_sage -- <diag/sage>
mod qk;
mod v;

use anyhow::{Context, Result, ensure};
use cudarc::{driver::*, nvrtc::Ptx};
use std::{fs, path::Path};

const BATCH: usize = 2;
const HEADED: usize = BATCH * 16;
const CHANNELS: usize = HEADED * 128;

fn bytes(dir: &Path, name: &str, size: usize) -> Result<Vec<u8>> {
    let path = dir.join(format!("{name}.bin"));
    ensure!(
        fs::metadata(&path)?.len() == size as u64,
        "unexpected length: {}",
        path.display()
    );
    let data = fs::read(&path)?;
    ensure!(data.len() == size, "incomplete read");
    Ok(data)
}

fn bf(dir: &Path, name: &str, n: usize) -> Result<Vec<u16>> {
    let data = bytes(dir, name, n * CHANNELS * 2)?;
    let values: Vec<_> = data
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    ensure!(
        values.iter().all(|v| v & 0x7f80 != 0x7f80),
        "non-finite {name}"
    );
    Ok(values)
}

fn check<const W: usize>(
    dir: &Path,
    name: &str,
    actual: impl ExactSizeIterator<Item = [u8; W]>,
) -> Result<usize> {
    let data = bytes(dir, name, actual.len() * W)?;
    let mut count = 0;
    for (i, (a, b)) in actual.zip(data.as_chunks::<W>().0).enumerate() {
        if a != *b {
            if count < 2 {
                eprintln!("{name} index={i} got={a:02x?} expected={b:02x?}");
            }
            count += 1;
        }
    }
    println!("{name} mismatches={count}/{}", data.len() / W);
    Ok(count)
}

fn config(x: usize, y: usize, z: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, z as u32),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn run(
    stream: &std::sync::Arc<CudaStream>,
    module: &std::sync::Arc<CudaModule>,
    dir: &Path,
    n: usize,
) -> Result<usize> {
    const M: usize = 1024;
    ensure!(matches!(n, 512 | 1024), "unsupported K length");
    let q = stream.clone_htod(&bf(dir, "q", M)?)?;
    let k = stream.clone_htod(&bf(dir, "k", n)?)?;
    let v = stream.clone_htod(&bf(dir, "v", n)?)?;
    let mut km = stream.alloc_zeros::<u16>(CHANNELS)?;
    let mut centered = stream.alloc_zeros::<u16>(n * CHANNELS)?;
    let mut qi = stream.alloc_zeros::<u8>(M * CHANNELS)?;
    let mut ki = stream.alloc_zeros::<u8>(n * CHANNELS)?;
    let mut vf = stream.alloc_zeros::<u8>(n * CHANNELS)?;
    let mut qs = stream.alloc_zeros::<f32>(HEADED * M / 4)?;
    let mut ks = stream.alloc_zeros::<f32>(HEADED * n / 16)?;
    let mut vs = stream.alloc_zeros::<f32>(CHANNELS)?;
    let mean = module.load_function("mean_k")?;
    let q8 = module.load_function("quant_q")?;
    let k8 = module.load_function("quant_k")?;
    let v8 = module.load_function("sage_v_bf16")?;
    // SAFETY: module, stream and disjoint device allocations belong to this
    // context. Driver allocations satisfy 2/4-byte scalar alignment. Every
    // mean CTA owns 128 columns of one head. Quant CTAs cover a single group
    // of 4/16 rows and 128 columns. Both supported N are multiples of 64,
    // M of 128. Products fit u32. Each V CTA writes one aligned packed row
    // with N entries. All launches, readbacks and releases are ordered on
    // this stream and no buffer or module is dropped before synchronization.
    unsafe {
        stream
            .launch_builder(&mean)
            .arg(&k)
            .arg(&mut km)
            .arg(&(n as u32))
            .launch(config(HEADED, 1, 1, 128))?;
        stream
            .launch_builder(&q8)
            .arg(&q)
            .arg(&mut qi)
            .arg(&mut qs)
            .arg(&km)
            .arg(&mut centered)
            .arg(&(M as u32))
            .launch(config(M / 4, HEADED, 1, 128))?;
        stream
            .launch_builder(&k8)
            .arg(&k)
            .arg(&mut ki)
            .arg(&mut ks)
            .arg(&km)
            .arg(&mut centered)
            .arg(&(n as u32))
            .launch(config(n / 16, HEADED, 1, 128))?;
        stream
            .launch_builder(&v8)
            .arg(&v)
            .arg(&mut vf)
            .arg(&mut vs)
            .arg(&(n as u32))
            .arg(&2.25f32)
            .launch(config(128, 16, BATCH, 256))?;
    }
    stream.synchronize()?;
    let mut errors = 0;
    for (key, t) in [("k_mean", &km), ("k_smooth", &centered)] {
        errors += check(
            dir,
            key,
            stream.clone_dtoh(t)?.into_iter().map(u16::to_le_bytes),
        )?;
    }
    for (key, t) in [("q_scale", &qs), ("k_scale", &ks), ("v_scale", &vs)] {
        errors += check(
            dir,
            key,
            stream.clone_dtoh(t)?.into_iter().map(f32::to_le_bytes),
        )?;
    }
    for (key, t) in [("q_int8", &qi), ("k_int8", &ki), ("v_fp8", &vf)] {
        errors += check(
            dir,
            key,
            stream.clone_dtoh(t)?.into_iter().map(u8::to_le_bytes),
        )?;
    }
    Ok(errors)
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("expected a Sage capture directory or --ptx")?;
    let source = format!(
        ".version 8.5\n.target sm_89\n.address_size 64\n{}\n{}",
        qk::ptx(),
        v::ptx()
    );
    if path == "--ptx" {
        print!("{source}");
        return Ok(());
    }
    let ctx = CudaContext::new(0)?;
    ensure!(ctx.compute_capability()? == (8, 9), "probe requires SM89");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(source))?;
    println!("device={}", ctx.name()?);
    let mut errors = 0;
    for (scope, n) in [("self", 1024), ("cross", 512)] {
        println!("{scope} Q=1024 K={n}");
        errors += run(&stream, &module, &Path::new(&path).join(scope), n)?;
    }
    ensure!(errors == 0, "{errors} bit mismatches");
    Ok(())
}
