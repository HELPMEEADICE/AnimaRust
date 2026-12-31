//! Native validator for the little-endian f32 traces emitted by tools/reference.py.
//! Read the two large layer dumps in bounded chunks. Only RGB needs a spatial
//! neighborhood. Keep its samples as byte pairs and filter eleven rows at a time.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Read,
    path::Path,
};

const PROFILE: &str = include_str!("../../../tools/fp16-flow.json");
const WINDOW: usize = 11;
type Moments = [f64; 5];

fn accumulate(sum: &mut Moments, sample: Moments, weight: f64) {
    for (s, v) in sum.iter_mut().zip(sample) {
        *s += v * weight;
    }
}

/// Mean valid-window RGB SSIM. The Gaussian and population covariance agree
/// with tools/compare.py. Channels are independent even at the row boundary.
fn ssim(pixels: &[[u8; 2]], width: usize, height: usize) -> f64 {
    let mut kernel: [f64; WINDOW] = std::array::from_fn(|i| {
        let x = (i as f64 - 5.) / 1.5;
        (-0.5 * x * x).exp()
    });
    let norm: f64 = kernel.iter().sum();
    kernel.iter_mut().for_each(|w| *w /= norm);
    let cols = (width + 1 - WINDOW) * 3;
    let mut ring = vec![[0.; 5]; cols * WINDOW];
    let mut total = 0.;
    let (c1, c2) = ((0.01_f64 * 255.).powi(2), (0.03_f64 * 255.).powi(2));
    for (i, row) in pixels.chunks_exact(width * 3).enumerate() {
        let base = (i % WINDOW) * cols;
        for j in 0..cols {
            let mut horizontal = [0.; 5];
            for (dx, &w) in kernel.iter().enumerate() {
                let [x, y] = row[j + dx * 3].map(f64::from);
                accumulate(&mut horizontal, [x, y, x * x, y * y, x * y], w);
            }
            ring[base + j] = horizontal;
            if i + 1 >= WINDOW {
                let mut local = [0.; 5];
                for (dy, &w) in kernel.iter().enumerate() {
                    accumulate(&mut local, ring[(i + 1 + dy) % WINDOW * cols + j], w);
                }
                let [x, y, xx, yy, xy] = local;
                let luma = (2. * x * y + c1) / (x * x + y * y + c1);
                let contrast = (2. * (xy - x * y) + c2) / (xx - x * x + yy - y * y + c2);
                total += luma * contrast;
            }
        }
    }
    total / ((height + 1 - WINDOW) * cols) as f64
}

fn read_tensor(path: &Path, bytes: usize) -> Result<File> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() == bytes as u64,
        "{}: expected {bytes} bytes, found {}",
        path.display(),
        meta.len()
    );
    Ok(file)
}

fn metrics(reference: &Path, candidate: &Path, shape: &[usize], rgb: bool) -> Result<Value> {
    ensure!(!shape.is_empty() && !shape.contains(&0), "empty tensor");
    if rgb {
        ensure!(
            shape.len() == 3 && shape[0] >= WINDOW && shape[1] >= WINDOW && shape[2] == 3,
            "RGB requires [height,width,3] with dimensions >= {WINDOW}"
        );
    }
    let count = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .context("element count overflow")?;
    let bytes = count.checked_mul(4).context("byte length overflow")?;
    let mut a = read_tensor(reference, bytes)?;
    let mut b = read_tensor(candidate, bytes)?;
    let mut left = vec![0u8; 64 * 1024];
    let mut right = vec![0u8; left.len()];
    let mut pixels = Vec::new();
    let mut max_abs = 0f64;
    let (mut abs, mut squared, mut aa, mut bb, mut ab) = (0., 0., 0., 0., 0.);
    let mut remaining = bytes;
    while remaining > 0 {
        let n = remaining.min(left.len());
        a.read_exact(&mut left[..n])?;
        b.read_exact(&mut right[..n])?;
        for (l, r) in left[..n]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(right[..n].as_chunks::<4>().0)
        {
            let x = f64::from(f32::from_le_bytes(*l));
            let y = f64::from(f32::from_le_bytes(*r));
            ensure!(x.is_finite() && y.is_finite(), "non-finite sample");
            let e = (x - y).abs();
            max_abs = max_abs.max(e);
            abs += e;
            squared += e * e;
            aa += x * x;
            bb += y * y;
            ab += x * y;
            if rgb {
                let pair = [x as u8, y as u8];
                ensure!(pair.map(f64::from) == [x, y], "invalid RGB sample");
                pixels.push(pair);
            }
        }
        remaining -= n;
    }
    let rmse = (squared / count as f64).sqrt();
    let relative = if aa > 0. {
        Some((squared / aa).sqrt())
    } else if squared == 0. {
        Some(0.)
    } else {
        None
    };
    let cosine = if aa == 0. || bb == 0. {
        f64::from(aa == bb)
    } else {
        (ab / (aa * bb).sqrt()).clamp(-1., 1.)
    };
    let mut row = json!({"max_abs":max_abs, "mean_abs":abs/count as f64, "rmse":rmse,
                          "relative_rmse":relative, "cosine":cosine});
    if rgb {
        row["psnr_db"] = if rmse == 0. {
            json!("inf")
        } else {
            json!(20. * (255. / rmse).log10())
        };
        row["ssim"] = json!(ssim(&pixels, shape[1], shape[0]));
    }
    Ok(row)
}

fn check(stage: &str, row: &Value, profile: &Value, failed: &mut Vec<String>) -> Result<()> {
    let base = stage.strip_prefix("neg_").unwrap_or(stage);
    let group = base.trim_end_matches(|c: char| c.is_ascii_digit());
    let rules = profile[group]
        .as_object()
        .with_context(|| format!("no profile for {stage}"))?;
    for (name, limit) in rules {
        if name == "psnr_db" && row[name] == "inf" {
            continue;
        }
        let threshold = limit.as_f64().context("invalid profile")?;
        let valid = row[name].as_f64().is_some_and(|v| match name.as_str() {
            "cosine" | "psnr_db" | "ssim" => v >= threshold,
            _ => v <= threshold,
        });
        if !valid {
            failed.push(format!(
                "{stage} {name}={} outside limit {threshold}",
                row[name]
            ));
        }
    }
    Ok(())
}

/// Compare every stage listed in the reference manifest. Files from the Rust
/// trace are checked independently of the generated image's PNG compression.
pub fn compare(reference: &Path, candidate: &Path) -> Result<()> {
    let manifest: Value = serde_json::from_slice(&fs::read(reference.join("manifest.json"))?)?;
    let shapes = manifest["shapes"]
        .as_object()
        .context("no reference shapes")?;
    ensure!(!shapes.is_empty(), "empty reference trace");
    let profile: Value = serde_json::from_str(PROFILE)?;
    let mut failed = Vec::new();
    for (stage, dims) in shapes {
        ensure!(
            !stage.is_empty()
                && stage
                    .bytes()
                    .all(|v| v.is_ascii_lowercase() || v.is_ascii_digit() || v == b'_'),
            "invalid tensor key {stage}"
        );
        let shape: Vec<usize> = serde_json::from_value(dims.clone())?;
        let name = format!("{stage}.bin");
        let row = metrics(
            &reference.join(&name),
            &candidate.join(&name),
            &shape,
            stage == "rgb",
        )
        .with_context(|| format!("checking {stage}"))?;
        check(stage, &row, &profile, &mut failed)?;
        println!("{}", json!({"stage":stage, "metrics":row}));
    }
    ensure!(
        failed.is_empty(),
        "validation failed\n{}",
        failed.join("\n")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssim_channels_are_separate() {
        let mut rows = vec![[0, 0]; 12 * 13 * 3];
        for p in rows.as_chunks_mut::<3>().0 {
            p[0][1] = 255;
        }
        let score = ssim(&rows, 13, 12);
        assert!((score - (2.0 + 1e-4 / 1.0001) / 3.).abs() < 1e-12);
    }

    #[test]
    fn errors_and_thresholds() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("anima-validate-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let a = dir.join("a");
        let b = dir.join("b");
        fs::write(&a, [3.0f32, 4.0].map(f32::to_le_bytes).concat())?;
        fs::write(&b, [0; 8])?;
        let row = metrics(&a, &b, &[2], false)?;
        let mut failed = Vec::new();
        check(
            "neg_pred",
            &row,
            &serde_json::from_str(PROFILE)?,
            &mut failed,
        )?;
        assert_eq!(failed.len(), 2);
        assert_eq!(row["max_abs"], 4.);
        assert_eq!(row["mean_abs"], 3.5);
        assert_eq!(row["relative_rmse"], 1.);
        assert!(metrics(&a, &b, &[3], false).is_err());
        assert!(metrics(&a, &b, &[usize::MAX, 2], false).is_err());
        fs::write(&b, [f32::NAN, 0.].map(f32::to_le_bytes).concat())?;
        assert!(metrics(&a, &b, &[2], false).is_err());
        fs::remove_file(a)?;
        fs::remove_file(b)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}
