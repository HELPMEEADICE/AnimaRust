//! Real-model integration tests. No external inference process is involved.
use anima_model::{Engine, Memory, Request};
use anima_tensor::Backend;
use anyhow::Result;
use std::{env, path::PathBuf};

fn exercise<B: Backend>(gpu: B) -> Result<()> {
    let base = PathBuf::from(env::var("ANIMA_MODEL")?);
    let te = PathBuf::from(env::var("ANIMA_TEXT")?);
    let vae = PathBuf::from(env::var("ANIMA_VAE")?);
    let a = PathBuf::from(env::var("ANIMA_LORA")?);
    let b = PathBuf::from(env::var("ANIMA_LORA2")?);
    let mut e = Engine::open(gpu, &base, Some(&te), Some(&vae), Memory::High)?;
    let req = Request {
        prompt: "masterpiece, detailed landscape, forest, mountains, sunrise".into(),
        negative: "low quality".into(),
        width: 256,
        height: 192,
        steps: 3,
        seed: 19,
        ..Default::default()
    };
    let draw = |e: &mut Engine<B>| e.generate(&req, |_, _| true).map(|im| im.rgb);
    assert!(e.generate(&req, |_, _| false).is_err());
    let initial = draw(&mut e)?;
    e.trim()?;
    let live = e.memory().0;
    e.set_loras(&[(a.clone(), 0.)])?;
    assert_eq!(
        draw(&mut e)?,
        initial,
        "zero-strength adapter changed pixels"
    );
    let config = [(a.clone(), 1.1), (b, -0.35)];
    let mut last = None;
    for _ in 0..3 {
        let start = std::time::Instant::now();
        let status = e.set_loras(&config)?;
        println!("switch {:?}: {status:?}", start.elapsed());
        let actual = draw(&mut e)?;
        assert!(initial != actual, "enabled adapters had no effect");
        if let Some(previous) = last {
            assert!(actual == previous, "repeated loads drifted");
        }
        last = Some(actual);
        assert!(e.set_loras(&[(base.clone(), 1.)]).is_err());
        e.set_loras(&[])?;
        assert!(draw(&mut e)? == initial, "unloaded output drifted");
        e.trim()?;
        assert_eq!(e.memory().0, live, "tracked GPU allocations leaked");
    }
    let start = std::time::Instant::now();
    e.merge_loras(&[(a.clone(), 0.6)])?;
    let merged = draw(&mut e)?;
    println!(
        "merge plus draw {:?}, memory {:?}",
        start.elapsed(),
        e.memory()
    );
    assert!(merged != initial);
    e.set_loras(&[(a, 0.6)])?;
    let runtime = draw(&mut e)?;
    let mae = runtime
        .iter()
        .zip(&merged)
        .map(|(&a, &b)| a.abs_diff(b) as f64)
        .sum::<f64>()
        / runtime.len() as f64;
    println!("runtime vs merged MAE={mae}");
    e.set_loras(&[])?;
    assert!(draw(&mut e)? == initial);
    e.trim()?;
    assert_eq!(e.memory().0, live);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires real Anima checkpoints and CUDA"]
fn cuda_switch() -> Result<()> {
    exercise(anima_cuda::Cuda::new(0)?)
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires real Anima checkpoints and Vulkan"]
fn vulkan_switch() -> Result<()> {
    exercise(anima_vulkan::Vulkan::new(0)?)
}
