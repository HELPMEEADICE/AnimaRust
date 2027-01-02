//! SM89 BF16 DiT, SageAttention2 and Wan decoder. Diagnostics are opt-in.
//! cargo run --release -p anima-cuda --example check_sage -- <diag/sage>
mod attention;
mod block;
mod chain;
pub mod convrot;
mod lt;
mod norm;
mod profile;
mod projection;
mod qk;
#[cfg(not(anima_embedded_ptx))]
mod source;
mod v;
mod vae;
use std::sync::Arc;

type DevicePipeline = dyn anima_tensor::SagePipeline<std::rc::Rc<crate::Allocation>>;

pub(super) fn open(
    stream: &Arc<CudaStream>,
    model: &anima_loader::Weights,
    vae: &anima_loader::Weights,
    capture: Option<std::rc::Rc<crate::profile::Profile>>,
) -> Result<Box<DevicePipeline>> {
    block::open(stream, model, vae, profile::Capture(capture))
}

fn aux_ptx(vae: bool) -> Result<Ptx> {
    #[cfg(anima_embedded_ptx)]
    {
        Ok(Ptx::from_src(if vae {
            include_str!(concat!(env!("OUT_DIR"), "/sage_vae.ptx"))
        } else {
            include_str!(concat!(env!("OUT_DIR"), "/sage_dit.ptx"))
        }))
    }
    #[cfg(not(anima_embedded_ptx))]
    {
        // SAFETY: only the trusted host NVRTC is probed. No user code is compiled.
        ensure!(
            unsafe { cudarc::nvrtc::sys::is_culib_present() },
            "development builds require NVRTC 12"
        );
        Ok(cudarc::nvrtc::compile_ptx_with_opts(
            if vae { source::VAE } else { source::BLOCK },
            cudarc::nvrtc::CompileOptions {
                arch: Some("compute_89"),
                ..Default::default()
            },
        )?)
    }
}

use anyhow::{Result, ensure};
use cudarc::{driver::*, nvrtc::Ptx};
use std::{fs, path::Path};

#[derive(Clone, Copy)]
struct Shape {
    batch: usize,
    queries: usize,
    keys: usize,
}

impl Shape {
    fn checked(batch: usize, queries: usize, keys: usize) -> Result<Self> {
        ensure!(
            matches!(batch, 1 | 2) && (1..=32768).contains(&queries) && (1..=32768).contains(&keys),
            "expected B=1 or 2, Q and K in 1..=32768"
        );
        Ok(Self {
            batch,
            queries,
            keys,
        })
    }
}

fn unpad<T: Copy>(mut values: Vec<T>, heads: usize, rows: usize, pitch: usize) -> Vec<T> {
    if rows != pitch {
        for h in 1..heads {
            let start = h * pitch * 128;
            values.copy_within(start..start + rows * 128, h * rows * 128);
        }
        values.truncate(heads * rows * 128);
    }
    values
}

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
    let data = bytes(dir, name, n * 2)?;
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
    Chain,
    Check,
    Profile,
    Compare,
}

fn run(
    stream: &std::sync::Arc<CudaStream>,
    module: &std::sync::Arc<CudaModule>,
    dir: &Path,
    shape: Shape,
    mode: Mode,
) -> Result<usize> {
    let Shape {
        batch,
        queries: m,
        keys: n,
    } = shape;
    let channels = batch * 16 * 128;
    let mut chain = if mode == Mode::Chain {
        ensure!(
            (batch, m, n) == (2, 1024, 1024),
            "expected first self attention"
        );
        Some(chain::Chain::new(stream, dir)?)
    } else {
        None
    };
    let folder = dir.join("diag/sage/self");
    let dir = if chain.is_some() {
        folder.as_path()
    } else {
        dir
    };
    let [q, k, v] = if let Some(c) = &chain {
        c.inputs(module)?
    } else {
        [
            stream.clone_htod(&bf(dir, "q", m * channels)?)?,
            stream.clone_htod(&bf(dir, "k", n * channels)?)?,
            stream.clone_htod(&bf(dir, "v", n * channels)?)?,
        ]
    };
    let (output, mut errors) = execute(
        module,
        Some(dir),
        shape,
        mode,
        [&q, &k, &v],
        &profile::Capture::default(),
        None,
    )?;
    if let Some(c) = &mut chain {
        errors += c.finish(module, &output)?;
        for (name, t) in [("q", &q), ("k", &k), ("v", &v)] {
            errors += check(
                dir,
                name,
                stream.clone_dtoh(t)?.into_iter().map(u16::to_le_bytes),
            )?;
        }
    }
    Ok(errors)
}

/// Cross-attention K and V are independent of the step, image and query.
/// Only Pipeline::prepare can install new conditioning. Its first operation
/// evicts every entry, including after a cancelled or failed request.
struct PackedKv {
    ki: CudaSlice<u8>,
    vf: CudaSlice<u8>,
    ks: CudaSlice<f32>,
    vs: CudaSlice<f32>,
}

impl PackedKv {
    fn bytes(&self) -> usize {
        self.ki.len() + self.vf.len() + (self.ks.len() + self.vs.len()) * 4
    }

    fn attention(
        &self,
        module: &Arc<CudaModule>,
        q: &CudaSlice<u16>,
        capture: &profile::Capture,
        m: usize,
    ) -> Result<CudaSlice<u16>> {
        let stream = q.stream();
        const HEADS: usize = 32;
        const N: usize = 512;
        const C: usize = HEADS * 128;
        ensure!(
            matches!(m, 1024 | 2304 | 3952 | 4096)
                && q.len() == m * C
                && self.ki.len() == N * C
                && self.vf.len() == N * C
                && self.ks.len() == HEADS * N / 16
                && self.vs.len() == C
                && Arc::ptr_eq(stream, self.ki.stream())
                && Arc::ptr_eq(stream, self.vf.stream())
                && Arc::ptr_eq(stream, self.ks.stream())
                && Arc::ptr_eq(stream, self.vs.stream()),
            "cross attention cache geometry or stream mismatch"
        );
        let mp = m.next_multiple_of(128);
        // SAFETY: m is bounded above by 4096. Driver-aligned slices stay
        // on this stream until their ordered drop. quant_q writes all four
        // rows and one scale per CTA, including padding. Every attention
        // CTA writes 64 complete rows before y can be returned.
        let (mut qi, mut qs, mut y) = unsafe {
            (
                stream.alloc::<u8>(mp * C)?,
                stream.alloc::<f32>(HEADS * mp / 4)?,
                stream.alloc::<u16>(mp * C)?,
            )
        };
        let q8 = module.load_function("quant_q")?;
        let attn = module.load_function("sage_attention")?;
        // SAFETY: quant_q masks reads beyond m and writes to the padded mp
        // pitch. Attention consumes that pitch, including the output of
        // synthetic queries, against exactly 512 unpadded keys. The next
        // layout transform discards these extra queries. All addresses are
        // driver aligned. quant_q ignores both K-only ABI slots. The five input
        // arrays are immutable. Disjoint outputs are stream ordered, and
        // cudarc guards keep all allocations live through their last use.
        unsafe {
            let event = capture.begin(stream, "sage.quant_q")?;
            stream
                .launch_builder(&q8)
                .arg(q)
                .arg(&mut qi)
                .arg(&mut qs)
                .arg(&0u64)
                .arg(&0u64)
                .arg(&(m as u32))
                .arg(&(mp as u32))
                .launch(config(mp / 4, HEADS, 1, 128))?;
            drop(event);
            let _event = capture.begin(stream, "sage.attention")?;
            stream
                .launch_builder(&attn)
                .arg(&qi)
                .arg(&self.ki)
                .arg(&self.vf)
                .arg(&qs)
                .arg(&self.ks)
                .arg(&self.vs)
                .arg(&mut y)
                .arg(&(N as u32))
                .arg(&(N as u32))
                .launch(config(mp / 64, HEADS, 1, 128))?;
        }
        Ok(y)
    }
}

fn value_kernel(shape: Shape) -> (&'static str, LaunchConfig) {
    let n = shape.keys;
    let vector = || config(16, 16, shape.batch, n.next_multiple_of(64) as u32 / 4);
    match n {
        512 | 1024 => ("sage_v_bf16", vector()),
        2304 | 3952 | 4096 => ("sage_v_wide", vector()),
        _ => ("sage_v_tail", config(128, 16, shape.batch, 256)),
    }
}

fn execute(
    module: &std::sync::Arc<CudaModule>,
    reference: Option<&Path>,
    shape: Shape,
    mode: Mode,
    [q, k, v]: [&CudaSlice<u16>; 3],
    capture: &profile::Capture,
    retain: Option<&mut Option<PackedKv>>,
) -> Result<(CudaSlice<u16>, usize)> {
    let Shape {
        batch,
        queries: m,
        keys: n,
    } = shape;
    let headed = batch * 16;
    let channels = headed * 128;
    let stream = q.stream();
    ensure!(
        q.len() == m * channels
            && k.len() == n * channels
            && v.len() == n * channels
            && std::sync::Arc::ptr_eq(stream, k.stream())
            && std::sync::Arc::ptr_eq(stream, v.stream()),
        "invalid QKV buffers"
    );
    let mp = m.next_multiple_of(128);
    let np = n.next_multiple_of(64);
    // SAFETY: Shape::checked bounds each pitch to 32768 and headed to 32.
    // CUDA provides aligned, disjoint storage. The first phase always runs
    // all kernels: mean writes 32 channels per CTA, Q/K write every padded
    // group of 4/16 rows and one scale per group, V writes all np bytes
    // per channel (including tail packets) and its scale. Attention writes
    // mp/64 complete 64-row tiles per head. No read precedes those stores.
    // All launches, cache use, copies and releases are on the owning stream.
    // On any error the slices drop without publication or host reads.
    let (mut km, mut qi, mut ki, mut vf, mut qs, mut ks, mut vs, mut output) = unsafe {
        (
            stream.alloc::<u16>(channels)?,
            stream.alloc::<u8>(mp * channels)?,
            stream.alloc::<u8>(np * channels)?,
            stream.alloc::<u8>(np * channels)?,
            stream.alloc::<f32>(headed * mp / 4)?,
            stream.alloc::<f32>(headed * np / 16)?,
            stream.alloc::<f32>(channels)?,
            stream.alloc::<u16>(mp * channels)?,
        )
    };
    let mean = module.load_function(match (batch, n) {
        (_, 1024) => "mean_k_1024",
        (2, 2304 | 3952 | 4096) => "mean_k_30",
        _ => "mean_k",
    })?;
    let q8 = module.load_function("quant_q")?;
    let k8 = module.load_function("quant_k")?;
    let (v_name, v_launch) = value_kernel(shape);
    let v8 = module.load_function(v_name)?;
    let attn = module.load_function(if np == n {
        "sage_attention"
    } else {
        "sage_attention_tail"
    })?;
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
            Mode::Check | Mode::Chain => 1,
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
                // mean CTA owns 32 columns. Masked Q/K loads and the mean
                // stop at the true length. Neither production kernel
                // dereferences the unused centered-K slot. INT8 storage uses padded pitches.
                // Vector V reads aligned groups of eight BF16 channels from
                // whole 16-row packets. Padded packets skip reads. One full
                // warp per 128 padded tokens, at most 32 shared partials
                // per channel. Both V variants write with pitch np.
                // Shape::checked bounds offsets below u32::MAX. Resources
                // use stream guards that order release after the final kernel.
                unsafe {
                    let event = capture.begin(stream, "sage.mean_k")?;
                    stream
                        .launch_builder(&mean)
                        .arg(k)
                        .arg(&mut km)
                        .arg(&(n as u32))
                        .launch(config(headed * 4, 1, 1, 512))?;
                    drop(event);
                    if bench {
                        times.push(stamp()?);
                    }
                    let event = capture.begin(stream, "sage.quant_q")?;
                    stream
                        .launch_builder(&q8)
                        .arg(q)
                        .arg(&mut qi)
                        .arg(&mut qs)
                        .arg(&0u64)
                        .arg(&0u64)
                        .arg(&(m as u32))
                        .arg(&(mp as u32))
                        .launch(config(mp / 4, headed, 1, 128))?;
                    drop(event);
                    if bench {
                        times.push(stamp()?);
                    }
                    let event = capture.begin(stream, "sage.quant_k")?;
                    stream
                        .launch_builder(&k8)
                        .arg(k)
                        .arg(&mut ki)
                        .arg(&mut ks)
                        .arg(&km)
                        .arg(&0u64)
                        .arg(&(n as u32))
                        .arg(&(np as u32))
                        .launch(config(np / 16, headed, 1, 128))?;
                    drop(event);
                    if bench {
                        times.push(stamp()?);
                    }
                    let _event = capture.begin(stream, "sage.quant_v")?;
                    stream
                        .launch_builder(&v8)
                        .arg(v)
                        .arg(&mut vf)
                        .arg(&mut vs)
                        .arg(&(n as u32))
                        .arg(&2.25f32)
                        .launch(v_launch)?;
                }
                if bench {
                    times.push(stamp()?);
                }
            }
            if phase != "quantize" {
                // SAFETY: contiguous, driver-aligned HND tensors share the same live
                // stream. Each CTA covers four 16-row warps of one head. K/V copies
                // are 16-byte aligned and bounded by 8192 bytes each. Barriers
                // guard tile reuse. Q/K storage pitches are multiples of 128/64
                // and synthetic keys are masked before the maximum. All
                // offsets fit u32, and each lane owns disjoint pairs of BF16 outputs.
                // All buffers use cudarc guards for ordered reuse and release.
                unsafe {
                    let _event = capture.begin(stream, "sage.attention")?;
                    stream
                        .launch_builder(&attn)
                        .arg(&qi)
                        .arg(&ki)
                        .arg(&vf)
                        .arg(&qs)
                        .arg(&ks)
                        .arg(&vs)
                        .arg(&mut output)
                        .arg(&(np as u32))
                        .arg(&(n as u32))
                        .launch(config(mp / 64, headed, 1, 128))?;
                }
                if bench {
                    times.push(stamp()?);
                }
            }
            if let Some((_, end)) = pairs.get(i) {
                end.record(stream)?;
            }
        }
        if reference.is_some() || mode != Mode::Check {
            stream.synchronize()?;
        }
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
                for events in times.as_chunks::<6>().0.iter().skip(5) {
                    samples.push(events[begin].elapsed_ms(&events[end])?);
                }
                println!("{phase} event_ms={samples:?}");
                samples.sort_by(f32::total_cmp);
                println!("{phase} median_ms={}", (samples[9] + samples[10]) * 0.5);
            }
        }
    }
    let Some(dir) = reference else {
        if let Some(slot) = retain {
            *slot = Some(PackedKv { ki, vf, ks, vs });
        }
        return Ok((output, 0));
    };
    let mut errors = check(
        dir,
        "k_mean",
        stream.clone_dtoh(&km)?.into_iter().map(u16::to_le_bytes),
    )?;
    for (key, t) in [("q_scale", &qs), ("k_scale", &ks), ("v_scale", &vs)] {
        errors += check(
            dir,
            key,
            stream.clone_dtoh(t)?.into_iter().map(f32::to_le_bytes),
        )?;
    }
    for (key, t, rows, pitch) in [
        ("q_int8", &qi, m, mp),
        ("k_int8", &ki, n, np),
        ("v_fp8", &vf, np, np),
    ] {
        errors += check(
            dir,
            key,
            unpad(stream.clone_dtoh(t)?, headed, rows, pitch)
                .into_iter()
                .map(u8::to_le_bytes),
        )?;
    }
    errors += check(
        dir,
        "out",
        unpad(stream.clone_dtoh(&output)?, headed, m, mp)
            .into_iter()
            .map(u16::to_le_bytes),
    )?;
    // Recompute the diagnostic tensor only after checking the production
    // K bytes, scales and attention. Never feed its outputs into inference.
    let trace = module.load_function("quant_k_trace")?;
    let mut centered = stream.alloc_zeros::<u16>(n * channels)?;
    // SAFETY: identical bounds and stream as quant_k above. Only valid
    // rows store into the disjoint driver-aligned BF16 buffer. ki and ks
    // are dead after the checks above. The same stream orders the copy
    // below and cudarc releases each allocation after its final use.
    unsafe {
        stream
            .launch_builder(&trace)
            .arg(k)
            .arg(&mut ki)
            .arg(&mut ks)
            .arg(&km)
            .arg(&mut centered)
            .arg(&(n as u32))
            .arg(&(np as u32))
            .launch(config(np / 16, headed, 1, 128))?;
    }
    errors += check(
        dir,
        "k_smooth",
        stream
            .clone_dtoh(&centered)?
            .into_iter()
            .map(u16::to_le_bytes),
    )?;
    Ok((output, errors))
}

fn generated_ptx() -> String {
    format!(
        ".version 8.7\n.target sm_89\n.address_size 64\n{}\n{}\n{}\n{}\n{}",
        qk::ptx(),
        v::ptx(),
        attention::ptx(),
        norm::ptx(),
        chain::layouts()
    )
}

// A real Forge capture names its subdirectories "self" and "cross".
// Use the native HND geometry for each call. The independent Python
// verifier also checks source hashes, strides, CFG order and operator names.
fn captured_shape(trace: &serde_json::Value) -> Result<Shape> {
    ensure!(
        trace["layout"] == "HND" && trace["masked"] == false && trace["causal"] == false,
        "expected unmasked non-causal HND attention"
    );
    let dims = |key: &str| -> Result<[usize; 4]> {
        Ok(serde_json::from_value(
            trace["tensors"][key]["shape"].clone(),
        )?)
    };
    let [batch, heads, m, d] = dims("q")?;
    let [b, h, n, k] = dims("k")?;
    ensure!(
        (heads, d) == (16, 128)
            && (b, h, k) == (batch, heads, d)
            && dims("v")? == [b, h, n, k]
            && dims("out")? == [batch, heads, m, d],
        "unexpected Q, K, V or output geometry"
    );
    Shape::checked(batch, m, n)
}

/// Run the independent fixed-input diagnostic modes of the check_sage example.
pub fn probe(path: &std::ffi::OsStr, option: Option<std::ffi::OsString>) -> Result<()> {
    let source = generated_ptx();
    if path == "--ptx" {
        print!("{source}");
        return Ok(());
    }
    let ctx = CudaContext::new(0)?;
    ensure!(ctx.compute_capability()? == (8, 9), "probe requires SM89");
    let stream = ctx.default_stream();
    let mode = match option {
        Some(x) if x == "--block" || x == "--stack" || x == "--prediction" => {
            let module = ctx.load_module(Ptx::from_src(source))?;
            return block::validate(
                &stream,
                &module,
                Path::new(path),
                x == "--block",
                x == "--prediction",
            );
        }
        Some(x) if x == "--conv-orders" => {
            return vae::probe::run(&stream, Path::new(path));
        }
        Some(x) if x == "--tune-bf16" => {
            return projection::tune(&stream, Path::new(path), lt::Dtype::BF16);
        }
        Some(x) if x == "--tune-fp16" => {
            return projection::tune(&stream, Path::new(path), lt::Dtype::FP16);
        }
        None => Mode::Check,
        Some(x) if x == "--chain" => Mode::Chain,
        Some(x) if x == "--bench" => Mode::Profile,
        Some(x) if x == "--compare" => Mode::Compare,
        _ => anyhow::bail!(
            "expected --prediction, --block, --stack, --chain, --bench, --compare, --conv-orders, --tune-bf16 or --tune-fp16"
        ),
    };
    let module = ctx.load_module(Ptx::from_src(source))?;
    println!("device={}", ctx.name()?);
    let mut errors = 0;
    let root = Path::new(path);
    if mode == Mode::Chain {
        errors += run(&stream, &module, root, Shape::checked(2, 1024, 1024)?, mode)?;
        ensure!(errors == 0, "{errors} bit mismatches");
        return Ok(());
    }
    let cases = if let Some(key) = root.file_name().and_then(|s| s.to_str()).filter(|s| {
        s.matches('x').count() == 2 && s.chars().all(|c| c.is_ascii_digit() || c == 'x')
    }) {
        let dims = key
            .split('x')
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let shape = Shape::checked(dims[0], dims[1], dims[2])?;
        vec![(
            if shape.queries == shape.keys {
                "self"
            } else {
                "cross"
            },
            shape,
        )]
    } else if root.join("manifest.json").try_exists()? {
        let meta: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
        let spatial = captured_shape(&meta["traces"]["self"])?;
        let cross = captured_shape(&meta["traces"]["cross"])?;
        ensure!(
            spatial.queries == spatial.keys
                && spatial.batch == cross.batch
                && spatial.queries == cross.queries,
            "inconsistent attention capture"
        );
        vec![("self", spatial), ("cross", cross)]
    } else {
        vec![
            ("self", Shape::checked(2, 1024, 1024)?),
            ("cross", Shape::checked(2, 1024, 512)?),
        ]
    };
    for (scope, shape) in cases {
        println!(
            "{scope} Q={} K={} batch={}",
            shape.queries, shape.keys, shape.batch
        );
        errors += run(&stream, &module, &root.join(scope), shape, mode)?;
    }
    ensure!(errors == 0, "{errors} bit mismatches");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an SM89 CUDA device"]
    fn zero_value_channels_are_finite() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        if ctx.compute_capability()? != (8, 9) {
            eprintln!("Sage zero-channel check requires SM89");
            return Ok(());
        }
        let stream = ctx.default_stream();
        let module = ctx.load_module(Ptx::from_src(generated_ptx()))?;
        for n in [512, 687, 1024, 2304, 3952, 4096] {
            let shape = Shape::checked(1, 128, n)?;
            let q = stream.alloc_zeros::<u16>(128 * 2048)?;
            let kv = stream.alloc_zeros::<u16>(n * 2048)?;
            let (y, _) = execute(
                &module,
                None,
                shape,
                Mode::Check,
                [&q, &kv, &kv],
                &profile::Capture::default(),
                None,
            )?;
            let words = stream.clone_dtoh(&y)?;
            assert!(
                words.iter().all(|x| x & 0x7fff == 0),
                "N={n}, first={:04x}",
                words[0]
            );
        }
        Ok(())
    }

    #[test]
    fn value_dispatch_bounds() -> Result<()> {
        for (n, warps) in [(2304, 18), (3952, 31), (4096, 32)] {
            let (name, launch) = value_kernel(Shape::checked(2, 128, n)?);
            assert_eq!(name, "sage_v_wide");
            assert_eq!(launch.grid_dim, (16, 16, 2));
            assert_eq!(launch.block_dim, (warps * 32, 1, 1));
            assert_eq!(warps as usize * 128, n.next_multiple_of(64));
            assert_eq!(n % 16, 0);
        }
        for n in [1, 687, 2303, 2305, 3951, 3953, 3968, 4097, 32768] {
            assert_eq!(value_kernel(Shape::checked(1, 128, n)?).0, "sage_v_tail");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an SM89 CUDA device"]
    fn vector_values_match_scalar_bits() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        if ctx.compute_capability()? != (8, 9) {
            eprintln!("Sage vector check requires SM89");
            return Ok(());
        }
        let stream = ctx.default_stream();
        let module = ctx.load_module(Ptx::from_src(generated_ptx()))?;
        for batch in [1, 2] {
            for n in [512, 1024, 2304, 3952, 4096] {
                let shape = Shape::checked(batch, 128, n)?;
                let channels = batch * 2048;
                let pitch = n.next_multiple_of(64);
                // Each channel's unique peak visits a different warp,
                // including the last valid row. Include zero channels,
                // subnormals, signed zero and exact binary fractions.
                let input: Vec<u16> = (0..channels * n)
                    .map(|i| {
                        let row = i / 128 % n;
                        let c = (i / (128 * n)) * 128 + i % 128;
                        let sign = ((row ^ c) as u16 & 1) << 15;
                        sign | match c % 128 {
                            0 => 0,
                            1 => 1,
                            _ if row == n - 1 - (c * 129 % n) => 0x4110,
                            _ => 0x3c00 + ((row * 37 + c * 19) % 1024) as u16,
                        }
                    })
                    .collect();
                let v = stream.clone_htod(&input)?;
                let pack = |(name, launch): (&str, LaunchConfig)| -> Result<_> {
                    let kernel = module.load_function(name)?;
                    let mut vf = stream.alloc_zeros::<u8>(channels * pitch)?;
                    let mut vs = stream.alloc_zeros::<u32>(channels)?;
                    // SAFETY: checked shapes, disjoint driver allocations on
                    // one stream, V is 16-byte aligned, scales are 4-byte
                    // aligned raw FP32 words. Both launches cover exactly
                    // channels*pitch bytes. DtoH completes before drop.
                    unsafe {
                        stream
                            .launch_builder(&kernel)
                            .arg(&v)
                            .arg(&mut vf)
                            .arg(&mut vs)
                            .arg(&(n as u32))
                            .arg(&2.25f32)
                            .launch(launch)?;
                    }
                    Ok((stream.clone_dtoh(&vf)?, stream.clone_dtoh(&vs)?))
                };
                let scalar = pack(("sage_v_tail", config(128, 16, batch, 256)))?;
                let vector = pack(value_kernel(shape))?;
                assert_eq!(scalar.1, vector.1, "scale B={batch} N={n}");
                assert_eq!(
                    scalar.0.iter().zip(&vector.0).position(|(x, y)| x != y),
                    None,
                    "E4M3 B={batch} N={n}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn captured_shape_keeps_real_query_and_key_lengths() -> Result<()> {
        let mut trace = serde_json::json!({
        "layout":"HND","causal":false,"masked":false,"tensors":{
            "q":{"shape":[2,16,3952,128]},"out":{"shape":[2,16,3952,128]},
            "k":{"shape":[2,16,512,128]},"v":{"shape":[2,16,512,128]}
        }});
        let shape = captured_shape(&trace)?;
        assert_eq!((shape.batch, shape.queries, shape.keys), (2, 3952, 512));
        trace["tensors"]["out"]["shape"][2] = 3968.into();
        assert!(captured_shape(&trace).is_err());
        Ok(())
    }

    #[test]
    fn bound_sage_offsets() {
        for (b, m, n) in [
            (0, 1, 1),
            (3, 1, 1),
            (1, 0, 1),
            (1, 2, 0),
            (2, 32769, 1),
            (2, 1, usize::MAX),
        ] {
            assert!(Shape::checked(b, m, n).is_err());
        }
        let shape = Shape::checked(2, 32768, 32768).unwrap();
        for rows in [shape.queries, shape.keys] {
            assert!(u32::try_from(shape.batch * 16 * rows * 128 * 2).is_ok());
        }
    }

    #[test]
    fn unpad_keeps_head_boundaries() {
        for (rows, pitch) in [(1, 128), (64, 64), (687, 704), (1008, 1024)] {
            let input: Vec<u32> = (0..4 * pitch * 128).map(|x| x as u32).collect();
            let actual = unpad(input, 4, rows, pitch);
            assert_eq!(actual.len(), 4 * rows * 128);
            for (i, x) in actual.into_iter().enumerate() {
                let head = i / (rows * 128);
                assert_eq!(x as usize, i + head * (pitch - rows) * 128);
            }
        }
    }
}
