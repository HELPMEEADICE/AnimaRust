//! File-backed matrix preparation microbenchmark, without PCIe or GPU work.
use anima_loader::Weights;
use anyhow::{Context, Result};
use half::{f16, slice::HalfFloatSliceExt};
use std::{hint::black_box, path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let model = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("provide a BF16 Anima checkpoint")?,
    );
    let w = Weights::open(&model)?;
    let names = w
        .names()
        .filter(|k| w.shape(k).is_some_and(|s| s.len() == 2) && !k.contains(".embed."))
        .collect::<Vec<_>>();
    let mut size = 0;
    let start = Instant::now();
    for &k in &names {
        let raw = w.raw(k)?;
        for page in raw.chunks(4096) {
            black_box(page[0]);
        }
        size += raw.len();
    }
    println!(
        "{} matrices, {size} bytes, touch {:.3} s",
        names.len(),
        start.elapsed().as_secs_f64()
    );
    for mode in ["direct", "reuse", "via-f32"] {
        let start = Instant::now();
        let mut scratch = Vec::new();
        for &k in &names {
            match mode {
                "direct" => {
                    black_box(w.f16(k)?);
                }
                "reuse" => {
                    w.fill_f16(k, &mut scratch)?;
                    black_box(&scratch);
                }
                _ => {
                    let values = w.f32(k)?;
                    let mut dst = vec![f16::ZERO; values.len()];
                    dst.convert_from_f32_slice(&values);
                    black_box(dst);
                }
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "{mode}: {elapsed:.3} s, {:.2} GB/s",
            size as f64 / elapsed / 1e9
        );
    }
    Ok(())
}
