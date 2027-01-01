//! Request-dependent Auto selection. Use the model paths in tools/test-hardware.ps1.
//! cargo test --release -p anima-cli --test sage_auto -- --ignored --nocapture
#![cfg(feature = "cuda")]

use anima_cuda::Cuda;
use anima_model::{
    Attention, Engine, Memory, Precision, PrecisionPolicy, Request, Sampler, Scheduler,
    prompt::Tokenizers,
};
use anima_tensor::Backend;
use anyhow::{Context, Result, ensure};
use std::{
    env,
    io::{self, Write},
    path::PathBuf,
};

fn draw(engine: &mut Engine<Cuda>, req: &Request, expected: Attention) -> Result<Vec<u8>> {
    let image = engine.generate(req, |_, _| true)?;
    let plan = engine.precision();
    let sage = expected == Attention::Sage;
    ensure!(
        plan.mode == Precision::Auto
            && plan.sage == sage
            && plan.half_attention == (expected == Attention::Fp16)
            && plan.source_text_weights == sage
            && plan.float_text
            && plan.mixed_dit
            && plan.mixed_vae
            && !plan.quantized,
        "expected {expected:?}, got {plan:?}"
    );
    ensure!((image.width, image.height) == (req.width, req.height));
    ensure!(image.rgb.len() == req.width * req.height * 3);
    if sage {
        ensure!(image.stats.cfg_batch == 2);
    } else if req.cfg == 1. {
        ensure!(image.stats.cfg_batch == 1);
    }
    Ok(image.rgb)
}

fn compare(
    engine: &mut Engine<Cuda>,
    req: &Request,
    expected: Attention,
    reference: &[u8],
    label: &'static str,
) -> Result<()> {
    let rgb = draw(engine, req, expected).context(label)?;
    ensure!(rgb.len() == reference.len(), "{label}: RGB length changed");
    let changed = rgb.iter().zip(reference).filter(|(x, y)| x != y).count();
    ensure!(changed == 0, "{label}: {changed} RGB bytes differ");
    Ok(())
}

#[test]
#[ignore = "requires CUDA SM89, standard BF16 Anima, Qwen, VAE and a matching LoRA"]
fn sage_auto() -> Result<()> {
    let gpu = Cuda::new(0)?;
    if !gpu.capabilities().native_bf16 {
        writeln!(
            io::stderr(),
            "SKIP sage_auto: CUDA device 0 lacks SM89 Sage support"
        )?;
        return Ok(());
    }
    let model = PathBuf::from(env::var("ANIMA_MODEL")?);
    let text = PathBuf::from(env::var("ANIMA_TEXT")?);
    let vae = PathBuf::from(env::var("ANIMA_VAE")?);
    let lora = [(PathBuf::from(env::var("ANIMA_LORA")?), 0.6)];
    let a = Request {
        prompt: "red cabin in a snowy forest, sunrise".into(),
        negative: "low quality, blurry".into(),
        steps: 2,
        seed: 1234,
        sampler: Sampler::Dpm2m,
        scheduler: Scheduler::Normal,
        ..Default::default()
    };
    let landscape = Request {
        height: 384,
        ..a.clone()
    };
    let single = Request {
        cfg: 1.,
        ..a.clone()
    };
    let long = ["lake"; 512].join(" ");
    ensure!(Tokenizers::new()?.encode(&long)?.t5.len() == 513);
    let positive = Request {
        prompt: long.clone(),
        ..a.clone()
    };
    let negative = Request {
        negative: long,
        ..a.clone()
    };

    // Identical text across the shape switch also exercises invalidation
    // of prompt embeddings computed from differently rounded weights.
    let mut auto = Engine::open(gpu, &model, Some(&text), Some(&vae), Memory::High)?;
    let first = draw(&mut auto, &a, Attention::Sage).context("initial Auto")?;
    let wide = draw(&mut auto, &landscape, Attention::Fp16).context("512x384")?;
    compare(&mut auto, &a, Attention::Sage, &first, "after shape change")?;
    let unguided = draw(&mut auto, &single, Attention::Fp16).context("CFG=1")?;
    let pos = draw(&mut auto, &positive, Attention::Fp16).context("long positive")?;
    let neg = draw(&mut auto, &negative, Attention::Fp16).context("long negative")?;
    compare(&mut auto, &a, Attention::Sage, &first, "after long prompts")?;
    let reports = auto.set_loras(&lora)?;
    ensure!(reports.len() == 1 && reports[0].matched > 0);
    let adapted = draw(&mut auto, &a, Attention::Fp16).context("LoRA loaded")?;
    auto.set_loras(&[])?;
    compare(&mut auto, &a, Attention::Sage, &first, "after LoRA unload")?;
    drop(auto);

    // Keep a single set of weights on the device. Compare actual pixels to
    // independently opened explicit policies, including every fallback case.
    let explicit = |attention| {
        Engine::open_with_precision(
            Cuda::new(0)?,
            &model,
            Some(&text),
            Some(&vae),
            Memory::High,
            PrecisionPolicy {
                attention,
                ..Default::default()
            },
        )
    };
    let mut sage = explicit(Attention::Sage)?;
    compare(&mut sage, &a, Attention::Sage, &first, "explicit Sage")?;
    drop(sage);

    let mut fp16 = explicit(Attention::Fp16)?;
    let locked = draw(&mut fp16, &a, Attention::Fp16)?;
    ensure!(
        locked != first,
        "the two explicit policies produced identical pixels"
    );
    for (req, rgb, label) in [
        (&landscape, &wide, "explicit 512x384"),
        (&single, &unguided, "explicit CFG=1"),
        (&positive, &pos, "explicit long positive"),
        (&negative, &neg, "explicit long negative"),
    ] {
        compare(&mut fp16, req, Attention::Fp16, rgb, label)?;
    }
    fp16.set_loras(&lora)?;
    compare(&mut fp16, &a, Attention::Fp16, &adapted, "explicit LoRA")?;
    ensure!(locked != adapted, "LoRA had no effect on the FP16 path");
    fp16.set_loras(&[])?;
    compare(
        &mut fp16,
        &a,
        Attention::Fp16,
        &locked,
        "FP16 lock after unload",
    )?;
    Ok(())
}
