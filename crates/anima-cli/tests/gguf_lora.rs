//! Real standalone Q4_K_S + 28-layer rank-32 style LoRA regression.
use anima_loader::{GgmlBlock, Weights, load_lora};
use anima_model::{Engine, Memory, Request};
use anima_tensor::Backend;
use anyhow::{Result, ensure};
use std::{collections::BTreeSet, env, path::PathBuf};

fn exercise<B: Backend>(gpu: B) -> Result<()> {
    let model = PathBuf::from(env::var("ANIMA_GGUF")?);
    let models = PathBuf::from(env::var("ANIMA_MODELS")?);
    let text = models.join("text_encoder/qwen_3_06b_base.safetensors");
    let vae = models.join("VAE/qwen_image_vae.safetensors");
    let lora = PathBuf::from(env::var("ANIMA_LORA")?);
    let delta_bytes = {
        let base = Weights::open(&model)?;
        let resolved = load_lora(&lora, &base, Some(&Weights::open(&text)?), 0.6)?;
        ensure!(resolved.errors.is_empty() && resolved.unmatched.is_empty());
        ensure!(resolved.layers.len() == 280);
        let mut names = BTreeSet::new();
        let (mut q4, mut q5, mut bytes) = (0, 0, 0);
        for layer in &resolved.layers {
            ensure!(names.insert(&layer.name) && layer.rank == 32);
            match base.ggml(&layer.name) {
                Some(GgmlBlock::Q4K) => q4 += 1,
                Some(GgmlBlock::Q5K) => q5 += 1,
                _ => anyhow::bail!("expected packed K-quant target {}", layer.name),
            }
            bytes += 2 * (layer.up.len() + layer.down.len()) as u64;
        }
        ensure!((q4, q5) == (248, 32));
        println!("Q4_K {q4}, Q5_K {q5}, low-rank FP16 bytes {bytes}");
        bytes
    };
    let mut engine = Engine::open(gpu, &model, Some(&text), Some(&vae), Memory::High)?;
    let req = Request {
        prompt: "masterpiece, best quality, scenery, a small red cabin beside a lake, mountains, pine trees, blue sky, clouds, sunlight, reflection".into(),
        negative: "low quality, blurry, worst quality".into(),
        width: 256,
        height: 192,
        steps: 3,
        seed: 1234,
        ..Default::default()
    };
    let draw = |e: &mut Engine<B>| -> Result<_> {
        let rgb = e.generate(&req, |_, _| true)?.rgb;
        e.trim()?;
        Ok((rgb, e.memory().0))
    };
    let base = draw(&mut engine)?;
    println!("after trim, base bytes {}", base.1);
    let mut previous = None;
    for _ in 0..2 {
        let positive = [(lora.clone(), 0.6)];
        let report = engine.set_loras(&positive)?;
        ensure!(report[0].matched == 280 && report[0].unmatched.is_empty());
        let active = draw(&mut engine)?;
        ensure!(active.0 != base.0, "adapter had no effect");
        ensure!(active.1 == base.1 + delta_bytes, "wrong resident delta");
        // A failed merge must leave the installed runtime branch untouched.
        ensure!(engine.merge_loras(&positive).is_err());
        ensure!(draw(&mut engine)? == active, "failed merge changed output");
        engine.set_loras(&[(lora.clone(), -0.35)])?;
        let negative = draw(&mut engine)?;
        ensure!(negative.0 != base.0 && negative.0 != active.0);
        ensure!(negative.1 == active.1);
        let pair = (active, negative);
        if let Some(ref last) = previous {
            ensure!(*last == pair, "hot switch drifted");
        }
        previous = Some(pair);
        engine.set_loras(&[(lora.clone(), 0.)])?;
        ensure!(draw(&mut engine)? == base, "zero failed to restore base");
        engine.set_loras(&[])?;
        ensure!(draw(&mut engine)? == base, "unload failed to restore base");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires standalone Q4_K_S, rank-32 LoRA and CUDA"]
fn cuda_gguf_lora() -> Result<()> {
    exercise(anima_cuda::Cuda::new(0)?)
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires standalone Q4_K_S, rank-32 LoRA and Vulkan"]
fn vulkan_gguf_lora() -> Result<()> {
    exercise(anima_vulkan::Vulkan::new(0)?)
}
