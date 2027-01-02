//! Real SM89 BF16 cache invalidation. Uses the paths in tools/test-hardware.ps1.
//! Run with cargo test --release -p anima-cli --test sage_cache -- --ignored --nocapture
#![cfg(feature = "cuda")]

use anima_cuda::Cuda;
use anima_model::{
    Attention, Engine, Memory, PrecisionPolicy, Request, Sampler, Scheduler, prompt::Tokenizers,
};
use anima_tensor::Backend;
use anyhow::{Result, bail, ensure};
use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

fn open(gpu: Cuda) -> Result<Engine<Cuda>> {
    let model = PathBuf::from(env::var("ANIMA_MODEL")?);
    let text = PathBuf::from(env::var("ANIMA_TEXT")?);
    let vae = PathBuf::from(env::var("ANIMA_VAE")?);
    let engine = Engine::open_with_precision(
        gpu,
        &model,
        Some(&text),
        Some(&vae),
        Memory::High,
        PrecisionPolicy {
            attention: Attention::Sage,
            ..Default::default()
        },
    )?;
    let plan = engine.precision();
    ensure!(plan.sage && plan.allow_cfg_batch && plan.source_text_weights && !plan.quantized);
    Ok(engine)
}

fn draw(engine: &mut Engine<Cuda>, req: &Request) -> Result<(Vec<u8>, u64)> {
    let image = engine.generate(req, |_, _| true)?;
    ensure!((image.width, image.height, image.stats.cfg_batch) == (req.width, req.height, 2));
    ensure!(engine.precision().sage_resolution == Some([req.width, req.height]));
    ensure!(image.rgb.len() == req.width * req.height * 3);
    ensure!(image.rgb.iter().any(|&v| v != image.rgb[0]), "flat image");
    ensure!(image.stats.peak >= image.stats.live && image.stats.live > 0);
    engine.trim()?;
    // Tracked resident storage only. This excludes transient Sage allocations.
    let live = engine.memory().0;
    ensure!(live > 0 && live <= image.stats.live);
    Ok((image.rgb, live))
}

fn rejected<T>(result: Result<T>, reason: &str) -> Result<()> {
    let Err(error) = result else {
        bail!("expected rejection containing {reason:?}");
    };
    ensure!(
        error.to_string().contains(reason),
        "expected {reason:?}, got {error:#}"
    );
    Ok(())
}

fn rejected_inputs(engine: &mut Engine<Cuda>, req: &Request) -> Result<()> {
    let lora = [(PathBuf::from(env::var("ANIMA_LORA")?), 0.6)];
    // Online deltas are still unsupported. sage_auto covers offline merges.
    rejected(engine.set_loras(&lora), "LoRA")?;
    ensure!(engine.precision().sage && engine.merged_matrices() == 0);

    // The first file the shared encoder would write must remain untouched.
    let dir = env::temp_dir().join(format!(
        "anima-sage-cache-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    fs::create_dir(&dir)?;
    let old = dir.join("qwen_ids.bin");
    fs::File::create_new(&old)?.write_all(b"previous run")?;
    let traced = Request {
        trace: Some(dir.clone()),
        ..req.clone()
    };
    let generate = engine.generate(&traced, |_, _| true);
    let encode = engine.encode_prompts(&req.prompt, &req.negative, Some(&dir));
    let saved = fs::read(&old)?;
    fs::remove_file(old)?;
    fs::remove_dir(dir)?;
    ensure!(saved == b"previous run", "overwrote an existing Sage trace");
    rejected(generate, "requires an empty directory")?;
    rejected(encode, "requires an empty directory")?;

    // Count the T5 end token. Accept a full context and reject one extra row
    // in either branch rather than silently truncating the condition.
    let full = ["lake"; 511].join(" ");
    let long = Request {
        prompt: format!("{full} lake"),
        ..req.clone()
    };
    let tokens = Tokenizers::new()?;
    ensure!(tokens.encode(&full)?.t5.len() == 512);
    ensure!(tokens.encode(&long.prompt)?.t5.len() == 513);
    for values in engine.encode_prompts(&full, &req.negative, None)? {
        ensure!(values.len() == 512 * 1024 && values.iter().all(|x| x.is_finite()));
    }
    rejected(engine.generate(&long, |_, _| true), "at most 512 T5 tokens")?;
    rejected(
        engine.encode_prompts(&req.prompt, &long.prompt, None),
        "at most 512 T5 tokens",
    )?;
    Ok(())
}

#[test]
#[ignore = "requires SM89 and the 40-block ConvRot256 checkpoint"]
fn convrot_cache() -> Result<()> {
    let gpu = Cuda::new(0)?;
    if !gpu.capabilities().native_bf16 {
        writeln!(io::stderr(), "SKIP convrot_cache on a non-SM89 device")?;
        return Ok(());
    }
    let model = PathBuf::from(env::var("ANIMA_MODELS")?)
        .join("Stable-diffusion/Anima-2.9B-preview-v1_int8_convrot.safetensors");
    let text = PathBuf::from(env::var("ANIMA_TEXT")?);
    let vae = PathBuf::from(env::var("ANIMA_VAE")?);
    let mut engine = Engine::open_with_precision(
        gpu,
        &model,
        Some(&text),
        Some(&vae),
        Memory::High,
        PrecisionPolicy {
            attention: Attention::SageInt8,
            ..Default::default()
        },
    )?;
    let plan = engine.precision();
    ensure!(plan.quantized && plan.sage && plan.dit_blocks == Some(40));
    let a = Request {
        prompt: "a red cabin in a snowy forest".into(),
        negative: "low quality, blurry".into(),
        seed: 1234,
        steps: 3,
        sampler: Sampler::Dpm2m,
        scheduler: Scheduler::Normal,
        ..Default::default()
    };
    let b = Request {
        prompt: "a blue ship at sea".into(),
        negative: "forest".into(),
        ..a.clone()
    };
    let first = draw(&mut engine, &a)?;
    ensure!(draw(&mut engine, &a)? == first);
    let other = draw(&mut engine, &b)?;
    ensure!(other.0 != first.0 && other.1 == first.1);
    rejected(engine.generate(&b, |done, _| done == 0), "cancelled")?;
    rejected(
        engine.generate(
            &Request {
                width: 768,
                height: 768,
                ..a.clone()
            },
            |_, _| true,
        ),
        "sage-int8 requires 512x512",
    )?;
    ensure!(
        engine
            .set_loras(&[(PathBuf::from(env::var("ANIMA_LORA")?), 0.6)])
            .is_err()
    );
    ensure!(
        draw(&mut engine, &a)? == first,
        "cached INT8 result changed after rejection"
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA SM89 and standard BF16 Anima, Qwen, VAE and LoRA paths"]
fn sage_cache() -> Result<()> {
    let gpu = Cuda::new(0)?;
    if !gpu.capabilities().native_bf16 {
        writeln!(
            io::stderr(),
            "SKIP sage_cache: CUDA device 0 lacks SM89 Sage support"
        )?;
        return Ok(());
    }
    let a = Request {
        prompt: "a red cabin in a snowy forest, sunrise".into(),
        negative: "low quality, blurry".into(),
        seed: 1234,
        steps: 3,
        sampler: Sampler::Dpm2m,
        scheduler: Scheduler::Normal,
        ..Default::default()
    };
    let b = Request {
        prompt: "a blue sailboat on the ocean, bright sunlight".into(),
        negative: "snow, trees, mountains".into(),
        ..a.clone()
    };
    let mut engine = open(gpu)?;
    let first = draw(&mut engine, &a)?;
    let switched = draw(&mut engine, &b)?;
    ensure!(switched.0 != first.0, "B reused A's result");
    ensure!(switched.1 == first.1, "resident bytes changed after B");
    ensure!(draw(&mut engine, &a)? == first, "A drifted after B");

    #[cfg(feature = "experimental-sage-memory")]
    {
        // A warm image has decoder weights resident throughout sampling.
        // Two packed branches, plus one INT8 K, FP8 V and both FP32 scale
        // tensors per layer must count at the peak but not after decoding.
        let warm = engine.generate(&a, |_, _| true)?;
        let kv = 2 * 32 * 512 * 128 + 4 * (32 * 512 / 16 + 32 * 128);
        let released = 2 * 512 * 1024 * 2 + 28 * kv;
        ensure!(warm.stats.peak >= warm.stats.live + released);
        ensure!(warm.rgb == first.0 && engine.condition_cache_hits() == 2);
        engine.trim()?;
        ensure!(engine.memory().0 == first.1);
    }

    // Cancel only after all cross-attention layers have seen B.
    let mut steps = Vec::new();
    let cancelled = engine.generate(&b, |done, total| {
        steps.push((done, total));
        done == 0
    });
    rejected(cancelled, "cancelled")?;
    ensure!(steps == [(0, b.steps), (1, b.steps)]);
    engine.trim()?;
    ensure!(
        engine.memory().0 <= first.1,
        "resident bytes grew on cancellation"
    );
    ensure!(draw(&mut engine, &a)? == first, "cancelled B affected A");

    rejected_inputs(&mut engine, &a)?;
    ensure!(
        draw(&mut engine, &b)? == switched,
        "failed requests affected B"
    );
    drop(engine);

    let mut fresh = open(Cuda::new(0)?)?;
    ensure!(
        draw(&mut fresh, &b)? == switched,
        "B differs from a fresh engine"
    );
    println!(
        "SM89 Sage A/B/A, cancellation and error recovery matched, {} tracked resident bytes",
        first.1
    );
    Ok(())
}

/// Identical token counts alone cannot distinguish the two orientations.
/// Compare with a cold engine so a table retained for *both* runs cannot
/// make an incorrect implementation pass a simple A/B/A replay.
#[test]
#[ignore = "requires SM89 with standard BF16 Anima, Qwen and VAE"]
fn sage_spatial_cache() -> Result<()> {
    let gpu = Cuda::new(0)?;
    if !gpu.capabilities().native_bf16 {
        eprintln!("SKIP sage_spatial_cache: requires SM89");
        return Ok(());
    }
    let mut engine = open(gpu)?;
    let request = |width, height| Request {
        prompt: "a red cabin in a snowy forest, sunrise".into(),
        negative: "low quality, blurry".into(),
        seed: 1234,
        steps: 2,
        sampler: Sampler::Dpm2m,
        scheduler: Scheduler::Normal,
        width,
        height,
        ..Default::default()
    };
    let base = request(512, 512);
    let portrait = request(832, 1216);
    let landscape = request(1216, 832);
    let a = draw(&mut engine, &base)?;
    let b = draw(&mut engine, &portrait)?;
    let c = draw(&mut engine, &landscape)?;
    ensure!(
        c.0 != b.0 && c.1 == b.1,
        "orientation change reused pixels or retained allocations"
    );
    ensure!(
        draw(&mut engine, &portrait)? == b,
        "portrait drifted after landscape"
    );
    rejected(
        engine.prepare_precision(&request(1664, 608)),
        "unsupported Sage image size",
    )?;
    draw(&mut engine, &request(768, 768))?;
    draw(&mut engine, &request(1024, 1024))?;
    ensure!(
        draw(&mut engine, &base)? == a,
        "512 image or residency changed after larger requests"
    );
    drop(engine);
    ensure!(
        draw(&mut open(Cuda::new(0)?)?, &landscape)? == c,
        "landscape differs from fresh engine"
    );
    Ok(())
}

/// Exercise default selection and a fallback without changing the prompt or
/// the image dimensions. A prepared fallback must not leak into the next draw.
#[test]
#[ignore = "requires SM89, 12 GiB free, standard BF16 weights and a matching DiT LoRA"]
fn sage_large_auto() -> Result<()> {
    let gpu = Cuda::new(0)?;
    if !gpu.capabilities().native_bf16 || gpu.available_bytes().is_none_or(|n| n < 12 << 30) {
        eprintln!("SKIP sage_large_auto: requires SM89 and 12 GiB free");
        return Ok(());
    }
    let model = PathBuf::from(env::var("ANIMA_MODEL")?);
    let text = PathBuf::from(env::var("ANIMA_TEXT")?);
    let vae = PathBuf::from(env::var("ANIMA_VAE")?);
    let lora = PathBuf::from(env::var("ANIMA_LORA")?);
    let mut engine = Engine::open(gpu, &model, Some(&text), Some(&vae), Memory::Auto)?;
    let req = Request {
        prompt: "a red cabin, pine forest, snow".into(),
        negative: "blurry".into(),
        width: 768,
        height: 768,
        seed: 1234,
        steps: 2,
        sampler: Sampler::Dpm2m,
        scheduler: Scheduler::Normal,
        ..Default::default()
    };
    ensure!(engine.memory_mode() == Memory::High);
    ensure!(engine.prepare_precision(&req)?.sage);
    let reference = draw(&mut engine, &req)?.0;
    let other = Request {
        sampler: Sampler::Euler,
        ..req.clone()
    };
    let fallback = engine.prepare_precision(&other)?;
    ensure!(
        !fallback.sage && fallback.auto_fallback.is_some() && fallback.sage_resolution.is_none()
    );
    engine.encode_prompts(&req.prompt, &req.negative, None)?;
    ensure!(!engine.precision().sage && !engine.precision().source_text_weights);
    ensure!(
        draw(&mut engine, &req)?.0 == reference,
        "stale text after fallback"
    );
    let report = engine.merge_loras(&[(lora, 0.6)])?;
    ensure!(report[0].matched > 0 && report[0].unmatched.is_empty());
    ensure!(!engine.prepare_precision(&req)?.sage);
    let small = Request {
        width: 512,
        height: 512,
        ..req.clone()
    };
    ensure!(engine.prepare_precision(&small)?.sage);
    engine.set_loras(&[])?;
    ensure!(
        draw(&mut engine, &req)?.0 == reference,
        "large Auto changed after unloading LoRA"
    );
    drop(engine);
    ensure!(
        draw(&mut open(Cuda::new(0)?)?, &req)?.0 == reference,
        "large Auto differs from explicit Sage"
    );
    Ok(())
}
