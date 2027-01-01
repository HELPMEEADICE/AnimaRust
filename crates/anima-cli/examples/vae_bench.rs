//! Independent VAE latency and repeatability on a fixed NCHW sampler output.
use anima_model::{Engine, Image, Memory, Precision, PrecisionPolicy, Stats};
use anima_tensor::Backend;
use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use serde_json::json;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Parser)]
struct Options {
    #[arg(long)]
    backend: String,
    #[arg(long, default_value_t = 0)]
    device: usize,
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    text_encoder: Option<PathBuf>,
    #[arg(long)]
    vae: Option<PathBuf>,
    #[arg(long)]
    latent: PathBuf,
    #[arg(long)]
    width: usize,
    #[arg(long)]
    height: usize,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "auto")]
    precision: Precision,
    #[arg(long, default_value = "high", value_parser = memory)]
    memory: Memory,
    #[arg(long, default_value_t = 3)]
    warmup: usize,
    #[arg(long, default_value_t = 10)]
    hot: usize,
}

fn memory(value: &str) -> Result<Memory, String> {
    match value {
        "auto" => Ok(Memory::Auto),
        "high" => Ok(Memory::High),
        "low" => Ok(Memory::Low),
        "normal" => Ok(Memory::Normal),
        "cpu-offload" => Ok(Memory::CpuOffload),
        _ => Err(format!("unknown memory mode {value}")),
    }
}

fn save(path: &Path, data: impl Iterator<Item = f32>) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    for x in data {
        out.write_all(&x.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}

fn run<B: Backend>(gpu: B, opt: &Options, z: &[f32]) -> Result<()> {
    let device = gpu.device_name();
    let mut engine = Engine::open_with_precision(
        gpu,
        &opt.model,
        opt.text_encoder.as_deref(),
        opt.vae.as_deref(),
        opt.memory,
        PrecisionPolicy {
            mode: opt.precision,
            ..Default::default()
        },
    )?;
    let mut first = Vec::<f32>::new();
    let mut first_stats = None;
    let mut samples = Vec::new();
    for index in 0..(1 + opt.warmup + opt.hot) {
        let start = Instant::now();
        let y = engine.decode_latent(z, opt.width, opt.height)?;
        let decode = start.elapsed();
        let (live, peak) = engine.memory();
        ensure!(
            y.len() == opt.width * opt.height * 3 && y.iter().all(|x| x.is_finite()),
            "invalid decoder output at iteration {index}"
        );
        let phase = if index == 0 {
            "first"
        } else if index <= opt.warmup {
            "warmup"
        } else {
            "hot"
        };
        let exact = index == 0
            || first
                .iter()
                .zip(&y)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        let row = json!({"phase":phase, "index":index, "seconds":decode.as_secs_f64(),
                         "live_bytes":live, "peak_bytes":peak, "repeat_exact":exact});
        println!("{row}");
        samples.push(row);
        if index == 0 {
            first = y;
            first_stats = Some(Stats {
                cfg_batch: 1,
                text: Duration::ZERO,
                denoise: Duration::ZERO,
                decode,
                live,
                peak,
            });
        }
    }
    // Standalone Auto resolves its precision on the first actual decode.
    let plan = engine.precision().report();
    let rgb = engine.quantize_rgb(&first);
    save(&opt.out.join("latent.bin"), z.iter().copied())?;
    save(&opt.out.join("vae.bin"), first.into_iter())?;
    save(&opt.out.join("rgb.bin"), rgb.iter().map(|&v| f32::from(v)))?;
    let image = Image {
        rgb,
        width: opt.width,
        height: opt.height,
        stats: first_stats.context("no VAE sample")?,
    };
    image.save(&opt.out.join("result.png"), "Fixed latent VAE diagnostic")?;
    let report = json!({"backend":opt.backend, "device":device, "precision":plan, "samples":samples,
                         "memory":format!("{:?}",engine.memory_mode()), "width":opt.width, "height":opt.height});
    serde_json::to_writer_pretty(File::create_new(opt.out.join("results.json"))?, &report)?;
    Ok(())
}

fn main() -> Result<()> {
    let opt = Options::parse();
    ensure!(
        (3..=10000).contains(&opt.warmup) && (10..=10000).contains(&opt.hot),
        "expected 3 or more warmups and 10 or more measurements, up to 10000 each"
    );
    ensure!(
        [opt.width, opt.height]
            .iter()
            .all(|n| (16..=4096).contains(n) && n.is_multiple_of(16)),
        "expected image dimensions in 16..=4096, divisible by 16"
    );
    // 16 * (height/8) * (width/8) little-endian f32 values = width*height bytes.
    let bytes = opt.width * opt.height;
    ensure!(
        fs::metadata(&opt.latent)?.len() == bytes as u64,
        "wrong latent length"
    );
    let data = fs::read(&opt.latent)?;
    ensure!(data.len() == bytes, "latent file changed while reading");
    let z: Vec<_> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect();
    ensure!(z.iter().all(|x| x.is_finite()), "non-finite latent");
    fs::create_dir(&opt.out).context("use a fresh output directory")?;
    match opt.backend.as_str() {
        #[cfg(feature = "cuda")]
        "cuda" => run(anima_cuda::Cuda::new(opt.device)?, &opt, &z),
        #[cfg(feature = "vulkan")]
        "vulkan" => run(
            anima_vulkan::Vulkan::with_precision(opt.device, opt.precision == Precision::Precise)?,
            &opt,
            &z,
        ),
        _ => bail!("unavailable backend {}", opt.backend),
    }
}
