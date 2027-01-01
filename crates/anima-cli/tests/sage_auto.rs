//! Request-dependent Auto selection. Use the model paths in tools/test-hardware.ps1.
//! cargo test --release -p anima-cli --test sage_auto -- --ignored --nocapture
#![cfg(feature = "cuda")]

use anima_cuda::Cuda;
use anima_loader::{Weights, load_lora_for_merge};
use anima_model::{
    Attention, Engine, Memory, Precision, PrecisionPolicy, Request, Sampler, Scheduler,
    prompt::Tokenizers,
};
use anima_tensor::Backend;
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
    env,
    io::{self, Write},
    path::{Path, PathBuf},
};

// The two files can target the same matrices. Count their union from
// the supplied weights, independently of the engine's active cache.
struct MergeCase {
    adapters: Vec<(PathBuf, f32)>,
    matched: Vec<usize>,
    targets: usize,
}

impl MergeCase {
    fn apply(&self, engine: &mut Engine<Cuda>) -> Result<()> {
        let reports = engine.merge_loras(&self.adapters)?;
        ensure!(reports.len() == self.adapters.len());
        for ((report, (path, _)), &count) in reports.iter().zip(&self.adapters).zip(&self.matched) {
            ensure!(
                &report.path == path
                    && report.matched == count
                    && report.unmatched.is_empty()
                    && report.errors.is_empty(),
                "unexpected merge report {report:?}"
            );
        }
        self.check(engine)
    }

    fn check(&self, engine: &Engine<Cuda>) -> Result<()> {
        let actual = engine.merged_matrices();
        ensure!(
            actual == self.targets,
            "expected {} merged matrices, got {actual}",
            self.targets
        );
        Ok(())
    }
}

fn merge_cases(model: &Path, text: &Path) -> Result<[MergeCase; 2]> {
    let base = Weights::open(model)?;
    let text = Weights::open(text)?;
    let mut targets = HashSet::new();
    let mut adapters = Vec::new();
    let mut matched = Vec::new();
    let mut add = |key: &str, strength: f32| -> Result<MergeCase> {
        let path = PathBuf::from(env::var(key)?);
        let lora = load_lora_for_merge(&path, &base, Some(&text), strength)?;
        ensure!(
            lora.errors.is_empty()
                && lora.unmatched.is_empty()
                && lora.layers.iter().any(|l| l.scale != 0.),
            "{key} must be a matching nonzero DiT LoRA"
        );
        adapters.push((path, strength));
        matched.push(lora.layers.len());
        for layer in lora.layers {
            ensure!(
                layer.name.starts_with("blocks."),
                "{key}: unexpected target {}",
                layer.name
            );
            if layer.scale != 0. {
                targets.insert(layer.name);
            }
        }
        Ok(MergeCase {
            adapters: adapters.clone(),
            matched: matched.clone(),
            targets: targets.len(),
        })
    };
    Ok([add("ANIMA_LORA", 0.6)?, add("ANIMA_LORA2", 0.35)?])
}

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

fn exact_f32(label: &str, actual: &[f32], expected: &[f32]) -> Result<()> {
    ensure!(
        actual.len() == expected.len()
            && !actual.is_empty()
            && actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
        "{label}: component output differs from its explicit plan"
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA SM89, standard BF16 Anima, Qwen, VAE and two matching DiT LoRAs"]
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
    let [one, both] = merge_cases(&model, &text)?;
    let lora = &one.adapters;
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
    // The same prompt pair is Sage-eligible on its own, but the prepared
    // non-square request must retain FP16-mediated text weights.
    ensure!(!auto.prepare_precision(&landscape)?.sage);
    let prepared_text = auto.encode_prompts(&a.prompt, &a.negative, None)?;
    ensure!(!auto.precision().source_text_weights && !auto.precision().sage);
    let wide = draw(&mut auto, &landscape, Attention::Fp16).context("512x384")?;
    compare(&mut auto, &a, Attention::Sage, &first, "after shape change")?;
    let unguided = draw(&mut auto, &single, Attention::Fp16).context("CFG=1")?;
    // A fixed 512-square latent cannot identify the CFG setting by itself.
    let z: Vec<_> = (0..65536).map(|i| (i % 127 - 63) as f32 / 64.).collect();
    let prepared_vae = auto.decode_latent(&z, 512, 512)?;
    ensure!(!auto.precision().sage);
    // Failed adapter requests preserve the last successfully prepared plan.
    ensure!(auto.set_loras(&[(PathBuf::new(), 1.)]).is_err());
    auto.encode_prompts(&a.prompt, &a.negative, None)?;
    ensure!(!auto.precision().sage);
    auto.clear_prepared_precision();
    let standalone_vae = auto.decode_latent(&z, 512, 512)?;
    ensure!(auto.precision().sage);
    ensure!(!auto.prepare_precision(&single)?.sage);
    auto.encode_prompts(&a.negative, &a.prompt, None)?;
    ensure!(auto.precision().sage, "unrelated prompt retained CFG=1");
    let pos = draw(&mut auto, &positive, Attention::Fp16).context("long positive")?;
    let neg = draw(&mut auto, &negative, Attention::Fp16).context("long negative")?;
    compare(&mut auto, &a, Attention::Sage, &first, "after long prompts")?;
    let reports = auto.set_loras(lora)?;
    ensure!(reports.len() == 1 && reports[0].matched > 0);
    ensure!(auto.merged_matrices() == 0);
    let adapted = draw(&mut auto, &a, Attention::Fp16).context("LoRA loaded")?;
    auto.set_loras(&[])?;
    auto.encode_prompts(&a.prompt, &a.negative, None)?;
    ensure!(auto.precision().sage, "unloaded adapter retained its plan");
    compare(&mut auto, &a, Attention::Sage, &first, "after LoRA unload")?;

    // Keep the prompts, noise and seed fixed. Only the merged weights
    // change, including the combined self QKV and cached cross K/V.
    auto.trim()?;
    let live_base = auto.memory().0;
    one.apply(&mut auto)?;
    let merged_a = draw(&mut auto, &a, Attention::Sage).context("Auto single merge")?;
    ensure!(merged_a != first, "single merge had no effect");
    auto.trim()?;
    let live_a = auto.memory().0;
    both.apply(&mut auto)?;
    let merged_b = draw(&mut auto, &a, Attention::Sage).context("Auto double merge")?;
    ensure!(
        merged_b != first && merged_b != merged_a,
        "second adapter had no effect"
    );
    // Fail after a valid first file. A partially applied replacement
    // would silently change the output even if the matrix count matched.
    let mut invalid = both.adapters.clone();
    invalid[0].1 = -0.5;
    invalid[1].1 = f32::NAN;
    let invalid = auto.merge_loras(&invalid).expect_err("invalid second LoRA");
    ensure!(
        invalid.to_string().contains("non-finite LoRA strength"),
        "unexpected error: {invalid:#}"
    );
    ensure!(auto.precision().sage);
    both.check(&auto)?;
    compare(
        &mut auto,
        &a,
        Attention::Sage,
        &merged_b,
        "failed merge kept B",
    )?;
    one.apply(&mut auto)?;
    compare(
        &mut auto,
        &a,
        Attention::Sage,
        &merged_a,
        "restored A after B",
    )?;
    auto.trim()?;
    ensure!(
        auto.memory().0 == live_a,
        "resident bytes changed after merge A/B/A"
    );
    let merged_cfg1 = draw(&mut auto, &single, Attention::Fp16).context("merged CFG=1")?;
    ensure!(merged_cfg1 != unguided, "CFG=1 dropped the merged LoRA");
    one.check(&auto)?;
    compare(
        &mut auto,
        &a,
        Attention::Sage,
        &merged_a,
        "merged A after CFG=1",
    )?;
    one.check(&auto)?;
    ensure!(auto.merge_loras(&[])?.is_empty() && auto.merged_matrices() == 0);
    compare(&mut auto, &a, Attention::Sage, &first, "Auto merge unload")?;
    auto.trim()?;
    ensure!(
        auto.memory().0 == live_base,
        "resident bytes changed after merge unload"
    );
    // The optional mixed file has 280 DiT and 196 Qwen projections.
    // Commit the new set off device before dropping the resident Sage plan.
    let text_mix = if let Some(path) = env::var_os("ANIMA_TEXT_LORA") {
        let specs = [(PathBuf::from(path), 0.8)];
        let report = auto.merge_loras(&specs)?;
        ensure!(report[0].matched == 476 && report[0].unmatched.is_empty());
        ensure!(auto.merged_matrices() == 476 && !auto.precision().sage);
        auto.trim()?;
        let deferred = auto.memory().0;
        ensure!(
            deferred < 1024 * 1024 * 1024,
            "fallback merge eagerly uploaded projections ({deferred} bytes)"
        );
        let rgb = draw(&mut auto, &a, Attention::Fp16)?;
        auto.merge_loras(&[])?;
        compare(&mut auto, &a, Attention::Sage, &first, "text mix unload")?;
        eprintln!("476 mixed targets, before draw {deferred} tracked device bytes");
        Some((specs, rgb))
    } else {
        None
    };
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
    exact_f32(
        "standalone VAE",
        &standalone_vae,
        &sage.decode_latent(&z, 512, 512)?,
    )?;
    compare(&mut sage, &a, Attention::Sage, &first, "explicit Sage")?;
    // Load B before A on an independent engine so both results must
    // survive a different cache history. Online replacement is atomic.
    both.apply(&mut sage)?;
    compare(&mut sage, &a, Attention::Sage, &merged_b, "explicit Sage B")?;
    let err = sage
        .set_loras(lora)
        .expect_err("Sage must reject online LoRA");
    ensure!(
        err.to_string().contains("LoRA"),
        "unexpected error: {err:#}"
    );
    both.check(&sage)?;
    compare(
        &mut sage,
        &a,
        Attention::Sage,
        &merged_b,
        "rejected online replacement",
    )?;
    one.apply(&mut sage)?;
    compare(&mut sage, &a, Attention::Sage, &merged_a, "explicit Sage A")?;
    ensure!(sage.set_loras(&[])?.is_empty() && sage.merged_matrices() == 0);
    compare(
        &mut sage,
        &a,
        Attention::Sage,
        &first,
        "explicit Sage unload",
    )?;
    drop(sage);

    let mut fp16 = explicit(Attention::Fp16)?;
    let locked_text = fp16.encode_prompts(&a.prompt, &a.negative, None)?;
    exact_f32("positive condition", &prepared_text[0], &locked_text[0])?;
    exact_f32("negative condition", &prepared_text[1], &locked_text[1])?;
    exact_f32(
        "prepared CFG=1 VAE",
        &prepared_vae,
        &fp16.decode_latent(&z, 512, 512)?,
    )?;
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
    fp16.set_loras(lora)?;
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
    one.apply(&mut fp16)?;
    compare(
        &mut fp16,
        &single,
        Attention::Fp16,
        &merged_cfg1,
        "explicit merged CFG=1",
    )?;
    if let Some((specs, rgb)) = text_mix {
        fp16.merge_loras(&specs)?;
        compare(
            &mut fp16,
            &a,
            Attention::Fp16,
            &rgb,
            "explicit text mixture",
        )?;
        ensure!(locked != rgb);
    }
    println!(
        "Sage and Auto single/double merge matched ({} / {} unique targets), including CFG=1 recovery",
        one.targets, both.targets
    );
    Ok(())
}
