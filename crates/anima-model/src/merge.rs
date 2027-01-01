//! Prepare an independent FP16 weight for caching. This is a load-time
//! operation. The base file and previously cached weights are never mutated.

use anima_loader::Layer;
use anyhow::{Result, ensure};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;
use std::borrow::Cow;

struct Factors<'a> {
    rank: usize,
    down: Cow<'a, [f32]>,
    up: Cow<'a, [f32]>,
    scale: f32,
}

// SM89 Torch FP32 mm splits these rank-eight products into three
// contiguous K ranges. The independent probe in tools/lora_reduction.py
// checks the unscaled products, before two low-precision rounding points.
fn split_rank8(n: usize, k: usize, rank: usize) -> bool {
    rank == 8 && matches!((n, k), (2048, 1024) | (1024, 2048))
}

fn rank8_row(row: &mut [f32], up: &[f32], down: &[f32]) {
    let k = row.len();
    let d: [&[f32]; 8] = std::array::from_fn(|i| &down[i * k..(i + 1) * k]);
    for (j, out) in row.iter_mut().enumerate() {
        let a = up[0] * d[0][j] + up[1] * d[1][j] + up[2] * d[2][j];
        let b = up[3] * d[3][j] + up[4] * d[4][j] + up[5] * d[5][j];
        let c = up[6] * d[6][j] + up[7] * d[7][j];
        *out = (a + b) + c;
    }
}

/// Precise preserves its original per-rank accumulation into the base.
/// Mixed follows Forge's offline merge with one FP16 delta per adapter.
pub(crate) fn merge(base: &[f16], layers: &[Layer], mixed: bool) -> Result<Vec<f16>> {
    let Some(first) = layers.first() else {
        return Ok(base.to_vec());
    };
    let (n, k) = (first.output, first.input);
    ensure!(
        k > 0 && n > 0 && n.checked_mul(k) == Some(base.len()),
        "invalid LoRA base shape"
    );
    let mut factors = Vec::new();
    for l in layers {
        ensure!(
            l.name == first.name
                && l.input == k
                && l.output == n
                && l.rank > 0
                && l.rank.checked_mul(k) == Some(l.down.len())
                && n.checked_mul(l.rank) == Some(l.up.len())
                && l.scale.is_finite(),
            "invalid LoRA pair for {}",
            first.name
        );
        if l.scale == 0. {
            continue;
        }
        if mixed && let Some((down, up)) = &l.merge_source {
            ensure!(
                down.len() == l.down.len() && up.len() == l.up.len(),
                "invalid merge source shape"
            );
            factors.push(Factors {
                rank: l.rank,
                scale: l.scale,
                down: Cow::Borrowed(down),
                up: Cow::Borrowed(up),
            });
            continue;
        }
        let mut up = l.up.to_f32_vec();
        if !mixed {
            for x in &mut up {
                *x *= l.scale;
            }
        }
        factors.push(Factors {
            rank: l.rank,
            scale: l.scale,
            down: Cow::Owned(l.down.to_f32_vec()),
            up: Cow::Owned(up),
        });
    }
    if factors.is_empty() {
        return Ok(base.to_vec());
    }

    // Each worker owns at most 128 KiB of FP32 accumulator for normal Anima
    // shapes. Keep a full row hot and vectorize across input channels.
    let tile = (32768 / k).max(1) * k;
    let mut out = Vec::new();
    out.try_reserve_exact(base.len())?;
    out.resize(base.len(), f16::ZERO);
    out.par_chunks_mut(tile)
        .enumerate()
        .try_for_each(|(idx, dst)| -> Result<()> {
            let start = idx * tile;
            let original = &base[start..start + dst.len()];
            let mut acc = original.to_f32_vec();
            if mixed {
                dst.copy_from_slice(original);
            }
            for f in &factors {
                if mixed {
                    acc.fill(0.);
                }
                for (i, row) in acc.chunks_exact_mut(k).enumerate() {
                    let origin = (start / k + i) * f.rank;
                    if mixed && split_rank8(n, k, f.rank) {
                        rank8_row(row, &f.up[origin..origin + 8], &f.down);
                        continue;
                    }
                    for (&a, b) in f.up[origin..origin + f.rank]
                        .iter()
                        .zip(f.down.chunks_exact(k))
                    {
                        for (value, &v) in row.iter_mut().zip(b) {
                            *value += a * v;
                        }
                    }
                }
                if mixed {
                    // Binary16 products fit exactly in FP32. Forge scales
                    // the finished dot product, rounds it to FP16, then
                    // updates the temporary FP16 weight before the next pair.
                    for (v, delta) in dst.iter_mut().zip(&acc) {
                        let change = f16::from_f32(f.scale * delta);
                        *v = f16::from_f32(v.to_f32() + change.to_f32());
                    }
                }
            }
            if !mixed {
                dst.convert_from_f32_slice(&acc);
            }
            ensure!(
                dst.iter().all(|v| v.is_finite()),
                "FP16 overflow merging {}",
                first.name
            );
            Ok(())
        })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank8_reduction_preserves_each_measured_group() {
        for (n, k) in [(2048, 1024), (1024, 2048)] {
            assert!(split_rank8(n, k, 8));
            assert!(!split_rank8(n, k, 32));
        }
        for (n, k) in [
            (1024, 1024),
            (2048, 2048),
            (3072, 1024),
            (1024, 3072),
            (2048, 8192),
            (8192, 2048),
        ] {
            assert!(!split_rank8(n, k, 8));
        }
        let large = 2f32.powi(27);
        for (terms, expected) in [
            ([large, 0., 0., -large, 1., 0., 0., 0.], 0.),
            ([large, 0., 0., -large, 0., 0., 1., 0.], 1.),
            ([0., 0., 1., 0., 0., 0., large, -large], 1.),
            ([large, -large, 1., 0., 0., 0., 0., 0.], 1.),
        ] {
            let mut row = [f32::NAN];
            rank8_row(&mut row, &[1.; 8], &terms);
            assert_eq!(row, [expected]);
        }
    }

    fn pair(scale: f32) -> Layer {
        Layer {
            name: "blocks.0.self_attn.q_proj.weight".into(),
            rank: 2,
            input: 3,
            output: 2,
            scale,
            merge_source: None,
            down: [1., 2., 3., -1., 1., 0.].map(f16::from_f32).to_vec(),
            up: [1., 0.5, 2., -1.].map(f16::from_f32).to_vec(),
        }
    }

    fn precise(base: &[f16], layers: &[Layer]) -> Result<Vec<f16>> {
        merge(base, layers, false)
    }

    #[test]
    fn mixed_preserves_subnormal_source_until_after_matmul() -> Result<()> {
        let mut layer = pair(1.);
        let tiny = 2f32.powi(-26);
        let up = vec![tiny, 0., 0., 0.];
        let down = vec![256., 0., 0., 0., 0., 0.];
        layer.up.convert_from_f32_slice(&up);
        layer.down.convert_from_f32_slice(&down);
        layer.merge_source = Some((down, up));
        let base = [f16::ZERO; 6];
        let layers = [layer];
        assert_eq!(merge(&base, &layers, true)?[0].to_f32(), 256. * tiny);
        assert_eq!(precise(&base, &layers)?[0], f16::ZERO);
        Ok(())
    }

    #[test]
    fn mixed_rounds_each_delta_and_each_weight_update() -> Result<()> {
        let base = [f16::ONE; 6];
        // Round the first change to 2^-11, a tie when added to 1.
        let layers = [0.0004884; 2].map(|scale| {
            let mut layer = pair(scale);
            layer.up[1] = f16::ZERO;
            layer
        });
        assert_eq!(merge(&base, &layers, true)?[0], f16::ONE);
        assert_ne!(precise(&base, &layers)?[0], f16::ONE);
        assert_eq!(base, [f16::ONE; 6]);
        assert!(merge(&base, &[pair(65504.)], true).is_err());
        Ok(())
    }

    #[test]
    fn merged_matches_low_rank_and_preserves_base() -> Result<()> {
        let original = [1., 2., 3., 4., 5., 6.].map(f16::from_f32);
        let layers = [pair(1.5), pair(-0.75)];
        let w = precise(&original, &layers)?;
        let x = [2., 3., -0.5];
        let mv = |weight: &[f16], input: &[f32]| {
            weight
                .chunks_exact(input.len())
                .map(|row| {
                    row.iter()
                        .zip(input)
                        .map(|(a, b)| a.to_f32() * b)
                        .sum::<f32>()
                })
                .collect::<Vec<_>>()
        };
        let mut expected = mv(&original, &x);
        for l in &layers {
            let change = mv(&l.up, &mv(&l.down, &x));
            for (target, v) in expected.iter_mut().zip(change) {
                *target += l.scale * v;
            }
        }
        assert_eq!(mv(&w, &x), expected);
        assert_eq!(precise(&original, &[pair(0.)])?, original);
        assert_eq!(precise(&original, &layers)?, w);
        assert_eq!(precise(&original, &[pair(1.), pair(-1.)])?, original);
        assert_eq!(precise(&original, &[])?, original);
        Ok(())
    }

    #[test]
    fn invalid_merge_is_rejected() {
        let base = [f16::ZERO; 6];
        let mut l = pair(1.);
        l.up.pop();
        assert!(precise(&base, &[l]).is_err());
        assert!(precise(&base, &[pair(f32::NAN)]).is_err());
        assert!(precise(&base, &[pair(65504.)]).is_err());
        assert!(precise(&base[..5], &[pair(1.)]).is_err());
    }

    /// Independent input check. Read only model and ordered adapter arguments,
    /// then compare the merged first-block weights with the Forge hook files.
    fn check_merged_block(dir: &std::path::Path) -> Result<()> {
        use anima_loader::{Weights, load_lora_for_merge};
        use anyhow::Context;
        use std::{collections::BTreeMap, fs, path::Path};
        let manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let args = &manifest["args"];
        let observed = manifest["lora_weights"]
            .as_object()
            .context("missing weight probes")?;
        ensure!(manifest["online_lora"] == false && observed.len() == 10);
        let model = Weights::open(Path::new(args["model"].as_str().context("model path")?))?;
        let mut groups: BTreeMap<String, Vec<Layer>> = BTreeMap::new();
        for spec in args["lora"].as_array().context("LoRA list")? {
            let (path, scale) = spec
                .as_str()
                .and_then(|s| s.rsplit_once(':'))
                .context("adapter")?;
            let lora = load_lora_for_merge(Path::new(path), &model, None, scale.parse()?)?;
            ensure!(lora.errors.is_empty() && lora.unmatched.is_empty());
            for layer in lora.layers {
                if layer.name.starts_with("blocks.0.") {
                    groups.entry(layer.name.clone()).or_default().push(layer);
                }
            }
        }
        ensure!(groups.len() == observed.len());
        let mut count = 0;
        let mut total_errors = 0;
        for (name, layers) in groups {
            let path = format!(
                "dit.{}",
                name.strip_suffix(".weight").context("projection")?
            );
            let meta = &observed[&path];
            ensure!(
                meta["dtype"] == "bfloat16",
                "unexpected final dtype for {path}"
            );
            let expected = fs::read(dir.join("diag").join(format!("{path}.weight.bin")))?;
            let values = merge(&model.f16(&name)?, &layers, true)?;
            ensure!(values.len().checked_mul(2) == Some(expected.len()));
            let mut errors = 0;
            for (i, (v, raw)) in values.iter().zip(expected.as_chunks::<2>().0).enumerate() {
                let actual = half::bf16::from_f32(v.to_f32()).to_bits();
                let reference = u16::from_le_bytes(*raw);
                if actual != reference {
                    if errors == 0 {
                        eprintln!("{path}[{i}] BF16 {actual:04x}, Forge {reference:04x}");
                    }
                    errors += 1;
                }
            }
            eprintln!("{path}: {errors} differences / {}", values.len());
            total_errors += errors;
            count += values.len();
        }
        eprintln!(
            "{}: {total_errors} differences / {count} words",
            dir.display()
        );
        ensure!(total_errors == 0, "merged weights differ from Forge");
        Ok(())
    }

    #[test]
    #[ignore = "requires ANIMA_MODELS and ANIMA_LORA for a native adapter"]
    fn native_projection() -> Result<()> {
        use anima_loader::{Weights, load_lora};
        use std::path::PathBuf;
        if let Some(dir) = std::env::var_os("ANIMA_RANK8_TRACE") {
            let dir = PathBuf::from(dir);
            for (n, k) in [(1024, 2048), (2048, 1024)] {
                let read = |key: &str, size: usize| -> Result<Vec<f32>> {
                    let data = std::fs::read(dir.join(format!("merge-{n}-8-{k}-{key}.bin")))?;
                    ensure!(data.len() == 4 * size);
                    Ok(data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect())
                };
                let up = read("up", n * 8)?;
                let down = read("down", 8 * k)?;
                let expected = read("mm", n * k)?;
                let mut row = vec![0.; k];
                for i in 0..n {
                    rank8_row(&mut row, &up[i * 8..i * 8 + 8], &down);
                    for (j, value) in row.iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            expected[i * k + j].to_bits(),
                            "mm {n}x{k} at {i},{j}"
                        );
                    }
                }
                eprintln!(
                    "rank 8: {} FP32 products bitwise identical for {n}x{k}",
                    n * k
                );
            }
        }
        if let Some(dirs) = std::env::var_os("ANIMA_MERGE_REFERENCES") {
            for dir in std::env::split_paths(&dirs) {
                check_merged_block(&dir)?;
            }
        }
        let root = PathBuf::from(std::env::var("ANIMA_MODELS")?);
        let path = PathBuf::from(std::env::var("ANIMA_LORA")?);
        let w = Weights::open(&root.join("Stable-diffusion/anima-base-v1.0.safetensors"))?;
        let adapter = load_lora(&path, &w, None, 0.85)?;
        let l = adapter
            .layers
            .iter()
            .find(|l| l.name == "blocks.0.self_attn.q_proj.weight")
            .ok_or_else(|| anyhow::anyhow!("adapter has no self-attention Q projection"))?;
        let base = w.f16(&l.name)?;
        let cached = precise(&base, std::slice::from_ref(l))?;
        let mv = |weight: &[f16], input: &[f64]| {
            weight
                .chunks_exact(input.len())
                .map(|row| {
                    row.iter()
                        .zip(input)
                        .map(|(a, b)| a.to_f64() * b)
                        .sum::<f64>()
                })
                .collect::<Vec<_>>()
        };
        let x = (0..l.input)
            .map(|i| (i as f64 * 0.123).sin())
            .collect::<Vec<_>>();
        let expected = mv(&base, &x);
        let delta = mv(&l.up, &mv(&l.down, &x));
        let actual = mv(&cached, &x);
        let mut error = 0.;
        let mut norm = 0.;
        for ((v, d), a) in expected.iter().zip(delta).zip(actual) {
            let ref_y = v + d * l.scale as f64;
            error += (ref_y - a).powi(2);
            norm += ref_y.powi(2);
        }
        let relative = (error / norm).sqrt();
        println!("FP16 merged projection vs FP64 unfused reference, relative L2 = {relative}");
        // Two binary16 units at 1.0 allow final matrix rounding plus its
        // amplification in the dot product for this fixed probe.
        assert!(relative < 2. * f16::EPSILON.to_f64());
        Ok(())
    }
}
