//! Development-only, single-process SM89 cache-miss and cache-hit measurements.
//! The external auditor supplies only weight paths, two prompt pairs and round count.
use anima_cuda::Cuda;
use anima_model::{Attention, Engine, Memory, PrecisionPolicy, Request, Sampler, Scheduler};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{env, fs, path::Path, time::Instant};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [model, text, vae, dir, a, negative_a, b, negative_b, rounds] = &args[..] else {
        anyhow::bail!(
            "expected model text vae output prompt_a negative_a prompt_b negative_b rounds"
        );
    };
    let rounds: usize = rounds.parse()?;
    ensure!(matches!(rounds, 1 | 14) && a != b && negative_a != negative_b);
    let dir = Path::new(dir);
    fs::create_dir(dir)?;
    let open = Instant::now();
    let mut engine = Engine::open_with_precision(
        Cuda::new(0)?,
        Path::new(model),
        Some(Path::new(text)),
        Some(Path::new(vae)),
        Memory::High,
        PrecisionPolicy {
            attention: Attention::Sage,
            ..Default::default()
        },
    )?;
    let init = open.elapsed().as_secs_f64();
    let plan = engine.precision();
    ensure!(plan.sage && !plan.quantized && plan.dit_blocks == Some(28));
    for i in 0..rounds {
        let (prompt, negative) = if i % 2 == 0 {
            (a, negative_a)
        } else {
            (b, negative_b)
        };
        let req = Request {
            prompt: prompt.clone(),
            negative: negative.clone(),
            seed: 1234 + i as u64,
            steps: 12,
            sampler: Sampler::Dpm2m,
            scheduler: Scheduler::Normal,
            ..Default::default()
        };
        // The first request in each round changes both prompts. The second
        // repeats them with the same seed, so it must yield identical pixels.
        let mut first = None;
        for hit in [false, true] {
            let index = 2 * i + usize::from(hit);
            let start = Instant::now();
            let image = engine.generate(&req, |_, _| true)?;
            let request = start.elapsed().as_secs_f64();
            let hits = engine.condition_cache_hits();
            ensure!(
                hits == 2 * usize::from(hit),
                "incorrect condition reuse at {index}"
            );
            ensure!(image.stats.cfg_batch == 2 && image.rgb.len() == 512 * 512 * 3);
            if hit {
                ensure!(first.as_ref().context("missing initial image")? == &image.rgb);
            }
            let save = Instant::now();
            image.save(
                &dir.join(format!("{index}.png")),
                "AnimaRust Sage cache comparison",
            )?;
            let png = save.elapsed().as_secs_f64();
            let stats = &image.stats;
            println!(
                "{}",
                json!({
                    "sage_memory":cfg!(feature="experimental-sage-memory"),
                    "memory":format!("{:?}",engine.memory_mode()),"cfg_batch":stats.cfg_batch,"index":index,"hits":hits,"seed":req.seed,"prompt_index":i%2,
                    "precision":engine.precision().report(),"init_s":init,
                    "request_rgb_s":request,"png_s":png,"text_s":stats.text.as_secs_f64(),
                    "denoise_s":stats.denoise.as_secs_f64(),"vae_s":stats.decode.as_secs_f64(),
                    "live":stats.live,"peak":stats.peak
                })
            );
            if !hit {
                first = Some(image.rgb);
            }
        }
    }
    Ok(())
}
