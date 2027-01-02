mod validate;
use anima_loader::{Weights, parse_tags};
use anima_model::{Attention, Engine, Memory, Precision, PrecisionPolicy, Request};
use anima_tensor::Backend;
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

#[derive(Parser)]
#[command(version, about = "Native Anima image inference")]
struct Cli {
    #[command(subcommand)]
    command: Action,
}
#[derive(Subcommand)]
enum Action {
    Devices,
    Inspect {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tensors: bool,
    },
    Generate(Options),
    Benchmark(Options),
    Validate(Options),
}
#[derive(Clone, Copy, ValueEnum, Debug)]
enum Mode {
    Auto,
    High,
    Normal,
    Low,
    CpuOffload,
}
#[derive(Args)]
struct Options {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    text_encoder: Option<PathBuf>,
    #[arg(long)]
    vae: Option<PathBuf>,
    #[arg(long,default_value=if cfg!(feature="cuda") {"cuda"} else {"vulkan"})]
    backend: String,
    /// auto = device and request dependent mixed precision, precise = regression, fast = throughput.
    #[arg(long,conflicts_with_all=["vulkan_precise","vulkan_fast"])]
    precision: Option<Precision>,
    #[arg(long)]
    dit_precision: Option<Precision>,
    #[arg(long)]
    text_precision: Option<Precision>,
    /// Widen dense Qwen and adapter weights directly to FP32 (Auto text only).
    #[arg(long)]
    source_text_weights: bool,
    #[arg(long)]
    vae_precision: Option<Precision>,
    /// DiT attention (auto, fp16, reference, sage, or experimental sage-int8).
    /// sage-int8 requires SM89, High memory, 40 ConvRot256 blocks and 512x512 without LoRA.
    /// Auto prefers Sage on supported SM89 BF16 models with 512x512 batched CFG and high memory.
    /// Also for 28-block DPM++ 2M Normal without LoRA at 768x768, 1024x1024,
    /// 832x1216 or 1216x832 with at least 12 GiB initially free.
    #[arg(long, default_value = "auto")]
    attention: Attention,
    /// Execute positive and negative conditions serially even when both fit.
    #[arg(long)]
    serial_cfg: bool,
    /// Use compensated Vulkan attention and reference projection reductions.
    /// Returns an error on devices without the required matrix capabilities.
    #[arg(long)]
    vulkan_precise: bool,
    /// Prefer throughput over reference rounding for Vulkan DiT attention.
    /// Optional ANIMA_VK_LEGACY_ALIGN diagnostics apply only to this switch.
    #[arg(long, conflicts_with = "vulkan_precise")]
    vulkan_fast: bool,
    #[cfg(feature = "vulkan")]
    #[arg(skip)]
    legacy_alignment: anima_vulkan::LegacyAlignment,
    #[arg(long, default_value_t = 0)]
    device: usize,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value = "")]
    negative: String,
    #[arg(long)]
    lora: Vec<String>,
    #[arg(long)]
    merge_lora: bool,
    #[arg(long)]
    lora_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 512)]
    width: usize,
    #[arg(long, default_value_t = 512)]
    height: usize,
    #[arg(long, default_value_t = 20)]
    steps: usize,
    #[arg(long, default_value_t = 4.)]
    cfg: f32,
    #[arg(long, default_value_t = 1.)]
    shift: f32,
    #[arg(long, default_value = "euler")]
    sampler: anima_model::Sampler,
    #[arg(long, default_value = "uniform")]
    scheduler: anima_model::Scheduler,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, default_value_t = 1)]
    batch_size: usize,
    #[arg(long)]
    nv_rng: bool,
    #[arg(long)]
    noise: Option<PathBuf>,
    #[arg(long)]
    dump: Option<PathBuf>,
    /// Save each benchmark RGB8 buffer out of band for paired validation.
    /// The destination must be new. Files are numbered from zero.
    #[arg(long)]
    benchmark_rgb_dir: Option<PathBuf>,
    #[arg(long)]
    reference: Option<PathBuf>,
    #[arg(long, default_value = "result.png")]
    output: PathBuf,
    #[arg(long, value_enum, default_value = "auto")]
    memory: Mode,
}
static STOP: AtomicBool = AtomicBool::new(false);

fn adapters(opt: &Options) -> Result<(String, Vec<(PathBuf, f32)>)> {
    let (prompt, tags) = parse_tags(&opt.prompt)?;
    let mut out = vec![];
    for arg in &opt.lora {
        let (path, scale) = arg
            .rsplit_once(':')
            .and_then(|(p, s)| Some((p, s.parse::<f32>().ok()?)))
            .unwrap_or((arg, 1.));
        out.push((PathBuf::from(path), scale));
    }
    for (name, scale) in tags {
        let root = opt
            .lora_dir
            .as_deref()
            .unwrap_or(Path::new("."))
            .canonicalize()?;
        let mut path = root.join(name);
        if !path.is_file() {
            path.as_mut_os_string().push(".safetensors");
        }
        let path = path
            .canonicalize()
            .with_context(|| format!("unknown LoRA {}, set --lora-dir", path.display()))?;
        ensure!(path.starts_with(&root), "tag outside LoRA directory");
        out.push((path, scale));
    }
    Ok((prompt, out))
}
fn run<B: Backend>(
    gpu: B,
    opt: &Options,
    bench: bool,
    validate: bool,
    start: Instant,
    started_unix_ns: u64,
) -> Result<()> {
    let gpu_init_s = start.elapsed().as_secs_f64();
    let device_name = gpu.device_name();
    ensure!(
        opt.batch_size > 0 && (opt.batch_size == 1 || opt.dump.is_none()),
        "use --dump with a single image"
    );
    if let Some(dir) = &opt.benchmark_rgb_dir {
        ensure!(bench, "--benchmark-rgb-dir is only available for benchmark");
        if let Some(parent) = dir.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::create_dir(dir)
            .with_context(|| format!("expected new RGB directory {}", dir.display()))?;
    }
    let memory = match opt.memory {
        Mode::Auto => Memory::Auto,
        Mode::High => Memory::High,
        Mode::Normal => Memory::Normal,
        Mode::Low => Memory::Low,
        Mode::CpuOffload => Memory::CpuOffload,
    };
    let policy = PrecisionPolicy {
        mode: opt.precision.unwrap_or_default(),
        dit: opt.dit_precision,
        text: opt.text_precision,
        source_text_weights: opt.source_text_weights,
        vae: opt.vae_precision,
        attention: opt.attention,
        serial_cfg: opt.serial_cfg,
    };
    let open = Instant::now();
    let mut engine = Engine::open_with_precision(
        gpu,
        &opt.model,
        opt.text_encoder.as_deref(),
        opt.vae.as_deref(),
        memory,
        policy,
    )?;
    let model_open_s = open.elapsed().as_secs_f64();
    let load = start.elapsed().as_secs_f64();
    let (prompt, loras) = adapters(opt)?;
    let switch = Instant::now();
    for report in if opt.merge_lora {
        engine.merge_loras(&loras)?
    } else {
        engine.set_loras(&loras)?
    } {
        eprintln!("{report:?}");
    }
    let switch = switch.elapsed().as_secs_f64();
    let noise = opt
        .noise
        .as_ref()
        .map(|p| -> Result<Vec<f32>> {
            let v = std::fs::read(p)?;
            ensure!(v.len() % 4 == 0, "expected little-endian f32 noise");
            Ok(v.as_chunks::<4>()
                .0
                .iter()
                .map(|a| f32::from_le_bytes(*a))
                .collect())
        })
        .transpose()?;
    let mut req = Request {
        prompt,
        negative: opt.negative.clone(),
        width: opt.width,
        height: opt.height,
        steps: opt.steps,
        cfg: opt.cfg,
        seed: opt.seed,
        shift: opt.shift,
        sampler: opt.sampler,
        scheduler: opt.scheduler,
        nv_rng: opt.nv_rng,
        noise,
        trace: opt.dump.clone(),
    };
    let prepare = Instant::now();
    engine.prepare_precision(&req)?;
    let mut precision = engine.precision_report();
    if opt.vulkan_fast {
        precision["mode"] = json!("legacy-vulkan-fast");
        #[cfg(feature = "vulkan")]
        if opt.legacy_alignment != anima_vulkan::LegacyAlignment::default() {
            let a = opt.legacy_alignment;
            precision["experimental"] = json!(true);
            precision["legacy_alignment"] = json!({
                "text_gemm_reference_splits": a.text_gemm,
                "qwen_causal_long_33_to_1024": a.qwen,
                "adapter_sdpa64_over_64": a.adapter,
                "dit_gemm_reference_splits": a.dit_gemm,
                "sdpa128_square": a.square,
                "sdpa128_rectangular": a.rect,
            });
        }
    }
    eprintln!("{device_name} precision: {precision}");
    let precision_init_s = prepare.elapsed().as_secs_f64();
    let load = load + precision_init_s;
    if validate && req.trace.is_none() {
        req.trace = Some("validation".into());
    }
    if validate {
        ensure!(opt.batch_size == 1, "validate requires a single image");
    }
    if let Some(reference) = &opt.reference {
        ensure!(validate, "--reference requires validate");
        let dump = req.trace.as_ref().context("missing trace directory")?;
        std::fs::create_dir_all(dump)?;
        ensure!(
            dump.canonicalize()? != reference.canonicalize()?,
            "choose a dump directory separate from the reference"
        );
    }
    for i in 0..opt.batch_size {
        req.seed = opt.seed.wrapping_add(i as u64);
        let now = Instant::now();
        let mut stamps = Vec::with_capacity(req.steps.min(10000));
        let request_start = Instant::now();
        let image = engine.generate(&req, |step, total| {
            if step > 0 {
                stamps.push(now.elapsed().as_secs_f64());
            }
            if !bench {
                eprint!(
                    "\rImage {} / {}   {step}/{total}   {:.2}s   ",
                    i + 1,
                    opt.batch_size,
                    now.elapsed().as_secs_f64()
                );
            }
            !STOP.load(Ordering::Relaxed)
        })?;
        let request_rgb_s = request_start.elapsed().as_secs_f64();
        if !bench {
            eprintln!();
        }
        let inference_s = now.elapsed().as_secs_f64();
        let mut last = image.stats.text.as_secs_f64();
        let steps_s: Vec<_> = stamps
            .into_iter()
            .map(|v| {
                let d = v - last;
                last = v;
                d
            })
            .collect();
        let mut path = opt.output.clone();
        if opt.batch_size > 1 {
            path.set_file_name(format!(
                "{}-{:04}.png",
                opt.output.file_stem().unwrap_or_default().to_string_lossy(),
                i + 1
            ));
        }
        let metadata = format!(
            "{}\nNegative prompt: {}\nSteps: {}, Sampler: {:?}, Scheduler: {:?}, Shift: {}, CFG scale: {}, Seed: {}, Size: {}x{}, Model: {}, LoRA: {:?}, Backend: {}, RNG: {}, AnimaRust {}",
            opt.prompt,
            req.negative,
            req.steps,
            req.sampler,
            req.scheduler,
            req.shift,
            req.cfg,
            req.seed,
            req.width,
            req.height,
            opt.model.file_name().unwrap_or_default().to_string_lossy(),
            loras
                .iter()
                .map(|(p, w)| (p.file_name().unwrap_or_default(), w))
                .collect::<Vec<_>>(),
            if opt.vulkan_precise {
                "vulkan-precise"
            } else {
                &opt.backend
            },
            if req.noise.is_some() {
                "injected"
            } else if req.nv_rng {
                "NV"
            } else {
                "CPU"
            },
            env!("CARGO_PKG_VERSION")
        );
        let png_s = if !bench || i == 0 {
            let save = Instant::now();
            image.save(&path, &metadata)?;
            Some(save.elapsed().as_secs_f64())
        } else {
            None
        };
        if let (Some(reference), Some(candidate)) = (&opt.reference, &req.trace) {
            validate::compare(reference, candidate)?;
        }
        if let Some(dir) = &opt.benchmark_rgb_dir {
            use std::io::Write;
            std::fs::File::create_new(dir.join(format!("{i}.rgb")))?.write_all(&image.rgb)?;
        }
        let s = &image.stats;
        // The prepared plan states eligibility only. Publish actual Vulkan
        // dispatches per image without changing the legacy mode metadata.
        if !opt.vulkan_fast && precision["vulkan_large_epilogues_enabled"].as_bool() == Some(true) {
            precision = engine.precision_report();
        }
        println!(
            "{}",
            json!({"precision":precision,
                "loras":loras.iter().map(|(p,w)| json!({"path":p,"strength":w})).collect::<Vec<_>>(),
                "merge_lora":opt.merge_lora,"merged_matrices":engine.merged_matrices(),
                "request_rgb_s":request_rgb_s,"condition_cache_hits":engine.condition_cache_hits(),
                "cfg_batch":s.cfg_batch,"device_name":device_name,"memory":format!("{:?}",engine.memory_mode()),
                "started_unix_ns":started_unix_ns,"gpu_init_s":gpu_init_s,"precision_init_s":precision_init_s,"model_open_s":model_open_s,
                "steps_s":steps_s,"inference_s":inference_s,"png_s":png_s,"backend":opt.backend,"vulkan_precise":opt.vulkan_precise,"seed":req.seed,"load_s":load,"lora_s":switch,"text_s":s.text.as_secs_f64(),"denoise_s":s.denoise.as_secs_f64(),"vae_s":s.decode.as_secs_f64(),"image_s":now.elapsed().as_secs_f64(),"elapsed_s":start.elapsed().as_secs_f64(),"it_s":opt.steps as f64/s.denoise.as_secs_f64(),"live_mib":s.live as f64/1048576.,"peak_mib":s.peak as f64/1048576.})
        );
    }
    Ok(())
}
fn main() -> Result<()> {
    let started_unix_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos() as u64;
    let action = Cli::parse().command;
    let bench = matches!(action, Action::Benchmark(_));
    let validate = matches!(action, Action::Validate(_));
    match action {
        Action::Devices => {
            #[cfg(feature = "cuda")]
            match anima_cuda::devices() {
                Ok(ds) => {
                    for (i, d) in ds.iter().enumerate() {
                        println!("cuda:{i} {d}")
                    }
                }
                Err(e) => eprintln!("CUDA: {e}"),
            }
            #[cfg(feature = "vulkan")]
            match anima_vulkan::devices() {
                Ok(ds) => {
                    for (i, d) in ds.iter().enumerate() {
                        println!("vulkan:{i} {d}")
                    }
                }
                Err(e) => eprintln!("Vulkan: {e}"),
            }
        }
        Action::Inspect { model, tensors } => {
            let w = Weights::open(&model)?;
            println!("{}", serde_json::to_string_pretty(&w.inspect())?);
            if tensors {
                for n in w.names() {
                    println!("{} {:?}", n, w.shape(n).unwrap())
                }
            }
        }
        Action::Generate(opt) | Action::Benchmark(opt) | Action::Validate(opt) => {
            ensure!(
                !(opt.vulkan_precise || opt.vulkan_fast) || opt.backend == "vulkan",
                "Vulkan precision flags require --backend vulkan"
            );
            let mut opt = opt;
            // Legacy Vulkan switches retain their historical arithmetic.
            if opt.vulkan_precise || opt.vulkan_fast {
                opt.precision = Some(Precision::Precise);
            }
            ctrlc::set_handler(|| STOP.store(true, Ordering::Relaxed))?;
            let start = Instant::now();
            match opt.backend.as_str() {
                #[cfg(feature = "cuda")]
                "cuda" => run(
                    anima_cuda::Cuda::new(opt.device)?,
                    &opt,
                    bench,
                    validate,
                    start,
                    started_unix_ns,
                )?,
                #[cfg(feature = "vulkan")]
                "vulkan" => {
                    use anima_vulkan::Vulkan;
                    let configured = std::env::var_os("ANIMA_VULKAN_SDPA");
                    let precise = opt.precision == Some(Precision::Precise) && !opt.vulkan_fast;
                    let sensitive = opt.dit_precision == Some(Precision::Precise)
                        || opt.attention == Attention::Reference;
                    let gpu = if opt.vulkan_fast {
                        if let Some(value) = std::env::var_os("ANIMA_VK_LEGACY_ALIGN") {
                            opt.legacy_alignment = value
                                .to_str()
                                .context("ANIMA_VK_LEGACY_ALIGN requires UTF-8")?
                                .parse()?;
                        }
                        Vulkan::with_legacy_alignment(opt.device, opt.legacy_alignment)?
                    } else if precise {
                        Vulkan::with_precision(opt.device, true)?
                    } else if sensitive && configured.is_none() {
                        Vulkan::prefer_precision(opt.device)?
                    } else {
                        Vulkan::new(opt.device)?
                    };
                    opt.vulkan_precise = gpu.compensated_attention(128)
                        && (precise || sensitive || !gpu.capabilities().half_attention);
                    run(gpu, &opt, bench, validate, start, started_unix_ns)?
                }
                _ => bail!("unavailable backend {}", opt.backend),
            }
        }
    }
    Ok(())
}
