//! Fixed-input SM89 development probe. No inference runtime dependencies.
//! cargo run --release -p anima-cuda --example check_sage -- <diag/sage>
mod attention;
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

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Check,
    Profile,
    Compare,
}

fn run(
    stream: &std::sync::Arc<CudaStream>,
    module: &std::sync::Arc<CudaModule>,
    dir: &Path,
    n: usize,
    mode: Mode,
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
    let attn = module.load_function("sage_attention")?;
    let mut output = stream.alloc_zeros::<u16>(M * CHANNELS)?;
    let stamp = || stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT));
    let bench = mode == Mode::Profile;
    let phases: &[&str] = if mode == Mode::Compare {
        &["total", "quantize", "fused"]
    } else {
        &["total"]
    };
    for &phase in phases {
        // Match bench_sage.py. Prime event handles before measurement and
        // keep component timing outside the complete Q/K/V -> output pass.
        let mut pairs = Vec::new();
        let count = match mode {
            Mode::Check => 1,
            Mode::Profile => 25,
            Mode::Compare => 110,
        };
        if mode == Mode::Compare {
            for _ in 0..count {
                pairs.push((stamp()?, stamp()?));
            }
            stream.synchronize()?;
        }
        let mut times = Vec::new();
        for i in 0..count {
            if let Some((start, _)) = pairs.get(i) {
                start.record(stream)?;
            }
            if phase != "fused" {
                if bench {
                    times.push(stamp()?);
                }
                // SAFETY: module, stream and disjoint device allocations belong to this
                // context. Driver allocations satisfy 2/4-byte scalar alignment. Every
                // mean CTA owns 32 columns of one head, 16 warps split N/16 rows each. Quant CTAs cover a single group
                // of 4/16 rows and 128 columns. Both supported N are multiples of 64,
                // M of 128. Products fit u32. Each V CTA reads 16-byte-aligned vectors and writes eight packed rows
                // with N entries. All launches, readbacks and releases are ordered on
                // this stream and no buffer or module is dropped before synchronization.
                unsafe {
                    stream
                        .launch_builder(&mean)
                        .arg(&k)
                        .arg(&mut km)
                        .arg(&(n as u32))
                        .launch(config(HEADED * 4, 1, 1, 512))?;
                    if bench {
                        times.push(stamp()?);
                    }
                    stream
                        .launch_builder(&q8)
                        .arg(&q)
                        .arg(&mut qi)
                        .arg(&mut qs)
                        .arg(&km)
                        .arg(&mut centered)
                        .arg(&(M as u32))
                        .launch(config(M / 4, HEADED, 1, 128))?;
                    if bench {
                        times.push(stamp()?);
                    }
                    stream
                        .launch_builder(&k8)
                        .arg(&k)
                        .arg(&mut ki)
                        .arg(&mut ks)
                        .arg(&km)
                        .arg(&mut centered)
                        .arg(&(n as u32))
                        .launch(config(n / 16, HEADED, 1, 128))?;
                    if bench {
                        times.push(stamp()?);
                    }
                    stream
                        .launch_builder(&v8)
                        .arg(&v)
                        .arg(&mut vf)
                        .arg(&mut vs)
                        .arg(&(n as u32))
                        .arg(&2.25f32)
                        .launch(config(16, 16, BATCH, n as u32 / 4))?;
                }
                if bench {
                    times.push(stamp()?);
                }
            }
            if phase != "quantize" {
                // SAFETY: contiguous, driver-aligned HND tensors share the same live
                // stream. Each CTA covers four 16-row warps of one head. K/V copies
                // are 16-byte aligned, bounded by 8192 bytes each and fenced before reuse. M=1024, N=512 or
                // 1024, and D=128 are exact multiples of the 16/64/32 MMA tiles. All
                // offsets fit u32, and each lane owns disjoint pairs of BF16 outputs.
                // No allocation or module is released until the stream synchronizes.
                unsafe {
                    stream
                        .launch_builder(&attn)
                        .arg(&qi)
                        .arg(&ki)
                        .arg(&vf)
                        .arg(&qs)
                        .arg(&ks)
                        .arg(&vs)
                        .arg(&mut output)
                        .arg(&(n as u32))
                        .launch(config(M / 64, HEADED, 1, 128))?;
                }
                if bench {
                    times.push(stamp()?);
                }
            }
            if let Some((_, end)) = pairs.get(i) {
                end.record(stream)?;
            }
        }
        stream.synchronize()?;
        if mode == Mode::Compare {
            let mut samples = Vec::new();
            for (a, b) in &pairs {
                samples.push(a.elapsed_ms(b)?);
            }
            println!("{phase} warmup_ms={:?}", &samples[..10]);
            let hot = &mut samples[10..];
            println!("{phase} event_ms={hot:?}");
            hot.sort_by(f32::total_cmp);
            println!("{phase} median_ms={}", (hot[49] + hot[50]) * 0.5);
        }
        if bench {
            for (phase, begin, end) in [
                ("mean", 0, 1),
                ("Q", 1, 2),
                ("K", 2, 3),
                ("V", 3, 4),
                ("quantize", 0, 4),
                ("attention", 4, 5),
                ("combined", 0, 5),
            ] {
                let mut samples = Vec::new();
                for events in times.chunks_exact(6).skip(5) {
                    samples.push(events[begin].elapsed_ms(&events[end])?);
                }
                println!("{phase} event_ms={samples:?}");
                samples.sort_by(f32::total_cmp);
                println!("{phase} median_ms={}", (samples[9] + samples[10]) * 0.5);
            }
        }
    }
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
    errors += check(
        dir,
        "out",
        stream
            .clone_dtoh(&output)?
            .into_iter()
            .map(u16::to_le_bytes),
    )?;
    Ok(errors)
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("expected a Sage capture directory or --ptx")?;
    let source = format!(
        ".version 8.7\n.target sm_89\n.address_size 64\n{}\n{}\n{}",
        qk::ptx(),
        v::ptx(),
        attention::ptx()
    );
    if path == "--ptx" {
        print!("{source}");
        return Ok(());
    }
    let mode = match std::env::args_os().nth(2) {
        None => Mode::Check,
        Some(x) if x == "--bench" => Mode::Profile,
        Some(x) if x == "--compare" => Mode::Compare,
        _ => anyhow::bail!("expected --bench or --compare"),
    };
    let ctx = CudaContext::new(0)?;
    ensure!(ctx.compute_capability()? == (8, 9), "probe requires SM89");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(source))?;
    println!("device={}", ctx.name()?);
    let mut errors = 0;
    for (scope, n) in [("self", 1024), ("cross", 512)] {
        println!("{scope} Q=1024 K={n}");
        errors += run(&stream, &module, &Path::new(&path).join(scope), n, mode)?;
    }
    ensure!(errors == 0, "{errors} bit mismatches");
    Ok(())
}
