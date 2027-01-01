//! Isolate the production Qwen + LLM adapter path. No DiT or VAE execution.
//! Include private modules verbatim so validation needs no new public API.
#[path = "../../../crates/anima-model/src/merge.rs"]
mod merge;
#[path = "../../../crates/anima-model/src/network.rs"]
mod network;
#[path = "../../../crates/anima-model/src/text.rs"]
mod text;

use anima_loader::{Weights, load_lora};
use anima_model::{prompt, Plan, Precision, PrecisionPolicy};
use anima_tensor::Backend;
use anyhow::{Context, Result, bail, ensure};
use network::Network;
use std::{collections::BTreeSet, env, path::PathBuf};

fn run<B: Backend>(backend: B) -> Result<()> {
    let models = PathBuf::from(env::var("ANIMA_MODELS")?);
    let lora = PathBuf::from(env::var("ANIMA_TEXT_LORA")?);
    let output = PathBuf::from(env::var("ANIMA_TRACE")?);
    let prompts = [
        ("", env::var("ANIMA_PROMPT")?),
        ("neg_", env::var("ANIMA_NEGATIVE")?),
    ];
    let tokens = prompt::Tokenizers::new()?;
    let mut net = Network::new(
        backend,
        Weights::open(&models.join("Stable-diffusion/anima-base-v1.0.safetensors"))?,
        Some(Weights::open(
            &models.join("text_encoder/qwen_3_06b_base.safetensors"),
        )?),
        Some(Weights::open(
            &models.join("VAE/qwen_image_vae.safetensors"),
        )?),
        false,
    )?;
    let mut base_bytes = 0;
    for (case, strength) in [("base", None), ("active", Some(0.8)), ("zero", Some(0.0))] {
        if let Some(s) = strength {
            let mut adapter = load_lora(&lora, &net.dit, Some(net.te()), s)?;
            ensure!(adapter.unmatched.is_empty() && adapter.errors.is_empty());
            // The mixed file also has 280 DiT targets. Keep Qwen only.
            adapter
                .layers
                .retain(|l| l.name.starts_with("model.layers."));
            ensure!(adapter.layers.len() == 196);
            let names: BTreeSet<_> = adapter.layers.iter().map(|l| &l.name).collect();
            ensure!(names.len() == 196, "duplicate Qwen target");
            net.set_loras(vec![adapter], network::LoraMode::Online)?;
        }
        net.trace.0 = Some(output.join(case));
        for (prefix, prompt) in &prompts {
            net.encode(tokens.encode(prompt)?, prefix)?;
        }
        // Vulkan reports reusable idle buffers too. Discard them before
        // comparing the resident base and adapter allocations on both GPUs.
        net.gpu.trim()?;
        let bytes = net.gpu.memory().0;
        println!("{case} live bytes after trim = {bytes}");
        match case {
            "base" => base_bytes = bytes,
            "active" => ensure!(bytes > base_bytes, "missing low-rank buffers"),
            _ => ensure!(bytes == base_bytes, "adapter memory not released"),
        }
    }
    net.clear_cache();
    net.gpu.trim()?;
    Ok(())
}

fn main() -> Result<()> {
    match env::args()
        .nth(1)
        .context("expected cuda or vulkan")?
        .as_str()
    {
        "cuda" => run(anima_cuda::Cuda::new(0)?),
        "vulkan" => run(anima_vulkan::Vulkan::new(0)?),
        _ => bail!("expected cuda or vulkan"),
    }
}
