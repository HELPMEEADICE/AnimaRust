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

fn check_repeat(expected: &[f32], actual: &[f32]) -> Result<()> {
    ensure!(expected.len() == actual.len(), "decoder length changed");
    if let Some(i) = expected
        .iter()
        .zip(actual)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        anyhow::bail!("repeated decoder first differs at HWC element {i}");
    }
    Ok(())
}

fn generate(path: &Path, out: &Path, replay: bool, benchmark: bool) -> Result<()> {
    if benchmark {
        ensure!(
            replay
                && ["ANIMA_PROFILE", "ANIMA_SAGE_VAE_TRACE"]
                    .iter()
                    .all(|k| std::env::var_os(k).is_none()),
            "benchmark requires a fixed latent without tracing or profiling"
        );
    }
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
    let mut timings = Vec::new();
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
        if benchmark {
            ensure!(engine.precision().sage, "expected Sage decoding");
            timings.push(decode.as_secs_f64());
            // The first two launches of the paired benchmark use --vae
            // for a single cold sample. Only the last process stays warm.
            for _ in 0..13 {
                let start = Instant::now();
                let repeat = engine.decode_latent(&z, width, height)?;
                timings.push(start.elapsed().as_secs_f64());
                check_repeat(&y, &repeat)?;
            }
        }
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
    let mut info = serde_json::json!({
        "request":a,"fixed_latent":replay,"precision":engine.precision().report(),
        "cfg_batch":image.stats.cfg_batch,"seconds_including_traces":{"text":image.stats.text.as_secs_f64(),
        "denoise":image.stats.denoise.as_secs_f64(),"decode":image.stats.decode.as_secs_f64()}
    });
    if benchmark {
        info["fixed_decode_seconds"] = serde_json::json!(timings);
    }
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
        Some(arg) if arg == "--sample" || arg == "--vae" || arg == "--bench-vae" => {
            let out = args.next().context("expected a new output directory")?;
            generate(
                Path::new(&path),
                Path::new(&out),
                arg != "--sample",
                arg == "--bench-vae",
            )
        }
        _ => anima_cuda::sage::probe(&path, mode),
    }
}

#[test]
fn fixed_decode_repeats_are_bitwise() {
    assert!(check_repeat(&[1., -0.], &[1., -0.]).is_ok());
    assert!(check_repeat(&[0.], &[-0.]).is_err());
    assert!(check_repeat(&[1.], &[]).is_err());
    assert!(check_repeat(&[1.], &[f32::from_bits(1f32.to_bits() + 1)]).is_err());
}
