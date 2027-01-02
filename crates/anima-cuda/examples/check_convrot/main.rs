//! Fixed-input SM89 diagnostic. The quantizer, dots and BF16 output consume
//! only the block input and original checkpoint. Reference files are read
//! for comparison after the corresponding GPU operations have completed.
mod int_mm;
mod ptx;
use anima_loader::Weights;
use anyhow::{Context, Result, ensure};
use cudarc::{driver::*, nvrtc::Ptx};
use std::{collections::BTreeSet, fs, path::Path, sync::Arc};

fn grid(x: usize, y: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn raw<const N: usize>(path: &Path, count: usize) -> Result<Vec<[u8; N]>> {
    let bytes = count.checked_mul(N).context("byte count overflow")?;
    ensure!(
        fs::metadata(path)?.len() == bytes as u64,
        "wrong size {}",
        path.display()
    );
    let data = fs::read(path)?;
    ensure!(data.len() == bytes);
    Ok(data.as_chunks::<N>().0.to_vec())
}

fn diff<const N: usize>(
    path: &Path,
    actual: impl ExactSizeIterator<Item = [u8; N]>,
) -> Result<usize> {
    let expected = raw::<N>(path, actual.len())?;
    Ok(actual.zip(expected).filter(|(a, b)| a != b).count())
}

fn input_output(name: &str) -> Result<(String, String)> {
    for part in ["self_attn", "cross_attn", "mlp"] {
        for i in 1..=2 {
            if name == format!("adaln_modulation_{part}.{i}") {
                return Ok((
                    format!("{part}.modulation.{}", i - 1),
                    format!("{part}.modulation.{i}"),
                ));
            }
        }
        if part != "mlp"
            && ["q_proj", "k_proj", "v_proj", "output_proj"]
                .iter()
                .any(|p| name == format!("{part}.{p}"))
        {
            return Ok((format!("{name}.in"), name.to_owned()));
        }
    }
    match name {
        "mlp.layer1" => Ok(("mlp.layer1.in".into(), name.to_owned())),
        "mlp.layer2" => Ok(("mlp.activation".into(), name.to_owned())),
        _ => anyhow::bail!("unexpected projection {name}"),
    }
}

struct Probe {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    weights: Weights,
}
impl Probe {
    fn compare(
        &self,
        block: &Path,
        reference: &Path,
        case: &serde_json::Value,
    ) -> Result<[usize; 6]> {
        let name = case["name"].as_str().context("missing name")?;
        let (src, dst) = input_output(name)?;
        let [m, n, k]: [usize; 3] = serde_json::from_value(case["mnk"].clone())?;
        let key = format!("blocks.0.{name}.weight");
        ensure!(
            matches!(
                (m, n, k),
                (2, 256, 2048)
                    | (2, 6144, 256)
                    | (2048, 2048, 2048)
                    | (1024, 2048, 1024)
                    | (2048, 8192, 2048)
                    | (2048, 2048, 8192)
            ) && self.weights.shape(&key) == Some([n, k].as_slice()),
            "bad geometry {name}: {m} {n} {k}"
        );
        let w = self.weights.int8(&key)?.context("INT8 weight required")?;
        ensure!(w.group == 256 && w.data.len() == n * k && w.scales.len() == n);
        let input: Vec<_> = raw::<2>(&block.join(format!("{src}.bin")), m * k)?
            .into_iter()
            .map(u16::from_le_bytes)
            .collect();
        ensure!(input.iter().all(|v| v & 0x7f80 != 0x7f80));
        let stream = &self.stream;
        let x = stream.clone_htod(&input)?;
        let weights = stream.clone_htod(w.data)?;
        let ws = stream.clone_htod(&w.scales)?;
        let mut q = stream.alloc_zeros::<u8>(m * k)?;
        let mut xs = stream.alloc_zeros::<f32>(m)?;
        let mut dots = stream.alloc_zeros::<i32>(m * n)?;
        let mut out = stream.alloc_zeros::<u16>(m * n)?;
        let width = k as u32;
        let rotate = self.module.load_function("rotate")?;
        // SAFETY: one 256-thread CTA per row. K is a positive multiple
        // of 256 up to 8192. Four radix-four passes address disjoint
        // quartets per pass, with block barriers. m*k fits u32. Driver
        // allocations have scalar alignment, no aliases, and stay on the
        // same stream through all launches, copies and ordered releases.
        unsafe {
            stream
                .launch_builder(&rotate)
                .arg(&x)
                .arg(&mut q)
                .arg(&mut xs)
                .arg(&width)
                .launch(grid(m, 1, 256))?;
        }
        if m == 2 {
            let dot = self.module.load_function("two_rows")?;
            // SAFETY: one warp per dot. K is divisible by 128; both
            // matrices are four-byte aligned and every packed read stays
            // in its row. Each warp writes one unique i32 bounded by
            // K*128*128. Same live stream and guarded releases as above.
            unsafe {
                stream
                    .launch_builder(&dot)
                    .arg(&q)
                    .arg(&weights)
                    .arg(&mut dots)
                    .arg(&width)
                    .launch(grid(n, 2, 32))?;
            }
        } else {
            int_mm::product(&q, &weights, &mut dots, [m, n, k])?;
        }
        let dir = reference.join(name);
        let mut bad = [0; 6];
        bad[0] = diff(
            &dir.join("activation.bin"),
            stream.clone_dtoh(&q)?.into_iter().map(u8::to_le_bytes),
        )?;
        bad[1] = diff(
            &dir.join("scale.bin"),
            stream.clone_dtoh(&xs)?.into_iter().map(f32::to_le_bytes),
        )?;
        bad[2] = diff(
            &dir.join("accumulator.bin"),
            stream.clone_dtoh(&dots)?.into_iter().map(i32::to_le_bytes),
        )?;
        for (i, order) in ["xw", "wx", "scales"].iter().enumerate() {
            let dequant = self.module.load_function(&format!("scale_{order}"))?;
            // SAFETY: N%256=0. Exactly m*n distinct BF16 outputs, with
            // row/column scale indices <m and <n. Inputs are immutable,
            // naturally aligned driver allocations. All transfers and
            // releases are ordered after this launch on the owning stream.
            unsafe {
                stream
                    .launch_builder(&dequant)
                    .arg(&dots)
                    .arg(&xs)
                    .arg(&ws)
                    .arg(&mut out)
                    .arg(&(n as u32))
                    .launch(grid(n / 256, m, 256))?;
            }
            bad[i + 3] = diff(
                &block.join(format!("{dst}.bin")),
                stream.clone_dtoh(&out)?.into_iter().map(u16::to_le_bytes),
            )?;
        }
        println!(
            "{name} {m}x{n}x{k} activation={} scale={} int32={} xw={} wx={} scales={}",
            bad[0], bad[1], bad[2], bad[3], bad[4], bad[5]
        );
        Ok(bad)
    }
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let source = ptx::source() + &ptx::scale_kernels();
    if args.len() == 1 && args[0] == "--ptx" {
        print!("{source}");
        return Ok(());
    }
    ensure!(args.len() == 3, "expected CHECKPOINT FORGE_CAPTURE REPLAY");
    let reference = Path::new(&args[2]);
    let block = Path::new(&args[1]).join("diag/block");
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(reference.join("report.json"))?)?;
    let cases = report["cases"].as_array().context("no cases")?;
    ensure!(cases.len() == 16);
    let ctx = CudaContext::new(0)?;
    ensure!(ctx.compute_capability()? == (8, 9));
    let probe = Probe {
        stream: ctx.default_stream(),
        module: ctx.load_module(Ptx::from_src(source))?,
        weights: Weights::open(Path::new(&args[0]))?,
    };
    let mut names = BTreeSet::new();
    let mut totals = [[0usize; 6]; 2];
    for case in cases {
        let name = case["name"].as_str().context("name")?;
        ensure!(names.insert(name));
        let bad = probe.compare(&block, reference, case)?;
        let group = usize::from(!name.starts_with("adaln_modulation_"));
        for (total, d) in totals[group].iter_mut().zip(bad) {
            *total += d;
        }
    }
    println!("gemv/gemm mismatch totals {totals:?}");
    ensure!(
        totals
            .iter()
            .all(|s| s[..3] == [0; 3] && s[3..].contains(&0)),
        "fixed-input mismatches"
    );
    Ok(())
}
