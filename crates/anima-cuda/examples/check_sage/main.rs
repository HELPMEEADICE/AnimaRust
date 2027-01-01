//! Exercise the native engine with only a JSON request, or run a fixed-input probe.
use anima_model::{Attention, Engine, Image, Memory, PrecisionPolicy, Request, Stats};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

fn save(dir: &Path, key: &str, values: &[f32]) -> Result<()> {
    use std::io::Write;
    let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::File::create_new(dir.join(format!("{key}.bin")))?.write_all(&bytes)?;
    Ok(())
}

fn generate(path: &Path, out: &Path, replay: bool) -> Result<()> {
    let request = if replay {
        path.join("manifest.json")
    } else {
        path.to_owned()
    };
    let config: serde_json::Value = serde_json::from_slice(&fs::read(request)?)?;
    let a = &config["args"];
    let field = |name: &str| a[name].as_str().with_context(|| format!("missing {name}"));
    let scalar = |name: &str| {
        a[name]
            .as_f64()
            .map(|x| x as f32)
            .with_context(|| format!("missing {name}"))
    };
    let steps = a["steps"].as_u64().context("missing steps")? as usize;
    let dimension = |name: &str| -> Result<usize> {
        Ok(usize::try_from(
            a[name]
                .as_u64()
                .with_context(|| format!("missing {name}"))?,
        )?)
    };
    let (width, height) = (dimension("width")?, dimension("height")?);
    ensure!(
        anima_tensor::supported_sage_size(width, height)
            && a["rng"] == "cpu"
            && a["lora"] == serde_json::json!([])
            && a["profile"] == "default"
            && a["serial"] == false
            && (1..=10000).contains(&steps),
        "expected a supported default merged CFG run with CPU RNG and no adapters"
    );
    fs::create_dir(out)?;
    let gpu = anima_cuda::Cuda::new(0)?;
    let mut engine = Engine::open_with_precision(
        gpu,
        Path::new(field("model")?),
        Some(Path::new(field("text_encoder")?)),
        Some(Path::new(field("vae")?)),
        Memory::High,
        PrecisionPolicy {
            attention: Attention::Sage,
            ..Default::default()
        },
    )?;
    let image = if replay {
        let raw = fs::read(path.join(format!("step{steps}.bin")))?;
        ensure!(raw.len() == width * height, "invalid reference size");
        let z: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let start = Instant::now();
        let y = engine.decode_latent(&z, width, height)?;
        let decode = start.elapsed();
        let rgb = engine.quantize_rgb(&y);
        save(out, "vae", &y)?;
        save(
            out,
            "rgb",
            &rgb.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        )?;
        let (live, peak) = engine.memory();
        Image {
            width,
            height,
            rgb,
            stats: Stats {
                cfg_batch: 0,
                text: Duration::ZERO,
                denoise: Duration::ZERO,
                decode,
                live,
                peak,
            },
        }
    } else {
        let req = Request {
            width,
            height,
            prompt: field("prompt")?.to_owned(),
            negative: field("negative")?.to_owned(),
            seed: a["seed"].as_u64().context("missing seed")?,
            steps,
            cfg: scalar("cfg")?,
            shift: scalar("shift")?,
            sampler: field("sampler")?.parse().map_err(anyhow::Error::msg)?,
            scheduler: field("scheduler")?.parse().map_err(anyhow::Error::msg)?,
            trace: Some(out.join("trace")),
            ..Default::default()
        };
        engine.generate(&req, |s, total| {
            println!("step {s}/{total}");
            true
        })?
    };
    let info = serde_json::json!({
        "request":a,"fixed_latent":replay,"precision":engine.precision().report(),
        "cfg_batch":image.stats.cfg_batch,"seconds_including_traces":{"text":image.stats.text.as_secs_f64(),
        "denoise":image.stats.denoise.as_secs_f64(),"decode":image.stats.decode.as_secs_f64()}
    });
    image.save(&out.join("result.png"), &info.to_string())?;
    fs::write(out.join("run.json"), serde_json::to_vec_pretty(&info)?)?;
    println!("{info}");
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .context("expected a capture directory, request or --ptx")?;
    let mode = args.next();
    match mode {
        Some(arg) if arg == "--sample" || arg == "--vae" => {
            let out = args.next().context("expected a new output directory")?;
            generate(Path::new(&path), Path::new(&out), arg == "--vae")
        }
        _ => anima_cuda::sage::probe(&path, mode),
    }
}
