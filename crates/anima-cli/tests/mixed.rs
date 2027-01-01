//! Operator probes with shared, deterministic inputs. All device-side work
//! goes through the same backend entry points as normal inference.
use anima_tensor::{Backend, Op};
use anyhow::{Result, ensure};
use half::f16;

fn round(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

fn wave(len: usize, mut state: u32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608.0 - 1.0
        })
        .collect()
}

fn rounding<B: Backend>(gpu: &B) -> Result<()> {
    let mut values = vec![
        0.,
        -0.,
        65504.,
        -65504.,
        2f32.powi(-25),
        2f32.powi(-24),
        3. * 2f32.powi(-25),
        -2f32.powi(-14),
        1. + 2f32.powi(-11),
        1. + 3. * 2f32.powi(-11),
    ];
    values.extend(wave(513, 37));
    let input = gpu.upload(&values)?;
    let result = gpu.run(Op::RoundF16, &[&input], values.len())?;
    for (&x, y) in values.iter().zip(gpu.read(&result, values.len())?) {
        assert_eq!(round(x).to_bits(), y.to_bits(), "rounding {x}");
    }
    let values = wave(3 * 193, 179);
    let x = gpu.upload(&values)?;
    for width in [3, values.len()] {
        let bias = wave(width, 911);
        let b = gpu.upload(&bias)?;
        let out = gpu.run(Op::HalfAdd { width }, &[&x, &b], values.len())?;
        for (i, y) in gpu.read(&out, values.len())?.into_iter().enumerate() {
            assert_eq!(
                round(round(values[i]) + round(bias[i % width])),
                y,
                "half add {i}"
            );
        }
    }
    Ok(())
}

// Read packed activation values through a half identity projection. The
// production API intentionally does not expose packed storage as f32.
fn unpack<B: Backend>(gpu: &B, buf: &B::Buf, rows: usize, k: usize) -> Result<Vec<f32>> {
    let mut eye = vec![f16::ZERO; k * k];
    eye.iter_mut().step_by(k + 1).for_each(|x| *x = f16::ONE);
    let w = gpu.weight(&eye)?;
    let y = gpu.run(Op::HalfGemm { m: rows, n: k, k }, &[buf, &w], rows * k)?;
    gpu.read(&y, rows * k)
}

fn packed<B: Backend>(gpu: &B) -> Result<()> {
    let values = [
        -5., -3., -1.2, -1., -0.7, -0.5, -0.01, 0., 0.01, 0.5, 0.7, 1., 1.2, 2., 3., 5.,
    ]
    .repeat(35);
    let x = gpu.upload(&values)?;
    let y = gpu.run(Op::HalfGelu, &[&x], values.len())?;
    for (x, result) in values.into_iter().zip(unpack(gpu, &y, 35, 16)?) {
        let z = f64::from(round(x));
        let expected =
            round((z * 0.5 * (1. + libm::erf(z * std::f64::consts::FRAC_1_SQRT_2))) as f32);
        ensure!(
            (result - expected).abs() <= 2e-7,
            "packed GELU {x}: {result} vs {expected}"
        );
    }

    let (h, w, c) = (3, 5, 6);
    let values = wave(h * w * c, 77);
    let x = gpu.upload(&values)?;
    for (factor, offset) in [(1, 0), (2, 7)] {
        let rows = h * w * factor * factor - offset;
        let op = Op::HalfIm2Col {
            h,
            w,
            c,
            factor,
            offset,
        };
        let y = gpu.run(op, &[&x], rows * 9 * c)?;
        let output = unpack(gpu, &y, rows, 9 * c)?;
        for (i, &value) in output.iter().enumerate() {
            let pos = offset + i / (9 * c);
            let row = (pos / (w * factor) + i / (3 * c) % 3).wrapping_sub(1);
            let col = (pos % (w * factor) + i / c % 3).wrapping_sub(1);
            let expected = if row >= h * factor || col >= w * factor {
                0.
            } else {
                round(values[((row / factor) * w + col / factor) * c + i % c])
            };
            assert_eq!(value, expected, "{op:?} at {i}");
        }
    }
    Ok(())
}

fn dense_mixed<B: Backend>(gpu: &B) -> Result<()> {
    // All integer products and sums are exact, including the last K tile.
    for (m, n, k) in [(13, 32, 64), (768, 2048, 2048)] {
        let input = wave(m * k, 7)
            .into_iter()
            .map(|x| (x * 32.).round())
            .collect::<Vec<_>>();
        let mut w = vec![f16::ZERO; n * k];
        for (i, row) in w.chunks_exact_mut(k).enumerate() {
            row[i % (k - 1)] = f16::ONE;
            row[k - 1] = f16::NEG_ONE;
        }
        let y = gpu.run(
            Op::MixedGemm { m, n, k },
            &[&gpu.upload(&input)?, &gpu.weight(&w)?],
            m * n,
        )?;
        for (i, v) in gpu.read(&y, m * n)?.into_iter().enumerate() {
            let off = i / n * k;
            assert_eq!(v, input[off + (i % n) % (k - 1)] - input[off + k - 1]);
        }
    }
    Ok(())
}

fn gemm_gelu<B: Backend>(gpu: &B) -> Result<()> {
    // The first size forces the portable fallback. The second exercises
    // the full Anima projection with a nontrivial FP16 rounding boundary.
    for (m, n, k) in [(17, 64, 32), (512, 8192, 2048)] {
        let mut x = vec![0f32; m * k];
        let mut w = vec![f16::ZERO; n * k];
        for (i, row) in x.chunks_exact_mut(k).enumerate() {
            row[0] = (i % 97) as f32 / 16. - 3. + 1. / 32768.;
            row[k / 2] = (i % 17) as f32 / 64.;
            row[k - 1] = 1. / 2048.;
        }
        for (j, row) in w.chunks_exact_mut(k).enumerate() {
            row[0] = f16::from_f32((j % 7) as f32 / 4. - 0.75);
            row[k / 2] = f16::from_f32((j % 31) as f32 / 16. - 1.);
            row[k - 1] = if j % 2 == 0 { f16::ONE } else { -f16::ONE };
        }
        let a = gpu.upload(&x)?;
        let b = gpu.weight(&w)?;
        let op = Op::GemmGelu { m, n, k };
        let packed = gpu.run(op, &[&a, &b], m * n)?;
        let y = gpu.run(Op::Gemm { m, n, k }, &[&a, &b], m * n)?;
        let separate = gpu.run(Op::HalfGelu, &[&y], m * n)?;
        // Flatten into 64-wide rows to avoid an 8192 x 8192 identity.
        let actual = unpack(gpu, &packed, m * n / 64, 64)?;
        let expected = unpack(gpu, &separate, m * n / 64, 64)?;
        for (i, (&got, want)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "{op:?} at {i}");
        }
    }
    Ok(())
}

fn matrices<B: Backend>(gpu: &B) -> Result<()> {
    for (m, n, k) in [(17, 67, 33), (65, 64, 96)] {
        let x = wave(m * k, 134);
        let w = wave(n * k, 97);
        let a = gpu.upload(&x)?;
        let b = gpu.upload(&w)?;
        let y = gpu.run(Op::TextGemm { m, n, k }, &[&a, &b], m * n)?;
        let bias = wave(n, 105);
        let op = Op::TextBiasGemm { m, n, k };
        ensure!(
            op.validate(&[(m * k, false), (n * k, false), (n - 1, false)], m * n)
                .is_err(),
            "truncated bias accepted"
        );
        let by = gpu.run(op, &[&a, &b, &gpu.upload(&bias)?], m * n)?;
        let by = gpu.read(&by, m * n)?;
        for (i, actual) in gpu.read(&y, m * n)?.into_iter().enumerate() {
            let dot = (0..k)
                .map(|j| f64::from(x[i / n * k + j]) * f64::from(w[i % n * k + j]))
                .sum::<f64>();
            ensure!(
                (f64::from(by[i]) - dot - f64::from(bias[i % n])).abs() < 1e-5,
                "biased FP32 GEMM at {i}"
            );
            ensure!(
                (f64::from(actual) - dot).abs() < 1e-5,
                "FP32 GEMM at {i}: {actual} vs {dot}"
            );
        }
    }
    // Exercise the VAE 64x96 tile with both kernel widths and final partial rows.
    for (m, n, k) in [(17, 67, 33), (65, 64, 96), (65, 96, 864), (3, 96, 1728)] {
        let x = wave(m * k, 134);
        let w = wave(n * k, 97);
        // Products have a common exact denominator, with enough significant
        // bits to distinguish an FP16 accumulator even in the shortest case.
        let quantize = |data: &[f32]| {
            data.iter()
                .map(|v| f16::from_f32((v * 64.).round() / 128.))
                .collect::<Vec<_>>()
        };
        let (x, w) = (quantize(&x), quantize(&w));
        let a = gpu.weight(&x)?;
        let b = gpu.weight(&w)?;
        let y = gpu.run(Op::HalfGemm { m, n, k }, &[&a, &b], m * n)?;
        for (i, actual) in gpu.read(&y, m * n)?.into_iter().enumerate() {
            let dot = (0..k)
                .map(|j| x[i / n * k + j].to_f32() * w[i % n * k + j].to_f32())
                .sum::<f32>();
            assert_eq!(actual, dot, "half GEMM at {i} ({m},{n},{k})");
        }
    }
    Ok(())
}

fn text_rotary<B: Backend>(gpu: &B) -> Result<()> {
    for dim in [64, 128] {
        let heads = 3;
        let src = wave(7 * heads * dim, 18);
        let table = wave(7 * dim, 137);
        let x = gpu.upload(&src)?;
        let t = gpu.upload(&table)?;
        let op = Op::TextRope { heads, dim };
        ensure!(
            op.validate(&[(src.len(), false), (table.len() - 1, false)], src.len())
                .is_err(),
            "truncated table"
        );
        let out = gpu.run(op, &[&x, &t], src.len())?;
        let expected = src.chunks_exact(dim).enumerate().flat_map(|(row, v)| {
            let cs = &table[row / heads * dim..][..dim];
            (0..dim).map(move |i| {
                let j = i % (dim / 2);
                let partner = if i < dim / 2 { -v[i + dim / 2] } else { v[j] };
                v[i] * cs[j] + partner * cs[j + dim / 2]
            })
        });
        for (a, b) in gpu.read(&out, src.len())?.into_iter().zip(expected) {
            assert_eq!(a.to_bits(), b.to_bits(), "eager text rotation");
        }
    }
    Ok(())
}

fn half_rotary<B: Backend>(gpu: &B) -> Result<()> {
    let (heads, dim) = (3, 128);
    let angles = [(1., 0.), (0.6, 0.8), (-0.8, 0.6)];
    let mut input = vec![];
    let mut table = vec![];
    for &(cos, sin) in &angles {
        table.extend([cos; 64]);
        table.extend([sin; 64]);
        for head in 0..heads {
            for i in 0..dim {
                let values = if i < 64 {
                    [-2., -1., 1., 2.]
                } else {
                    [1., -2., 2., -1.]
                };
                input.push(values[(head + i) % 4]);
            }
        }
    }
    let scales = [0.5, 1., 1.25, 1.5].repeat(32);
    let inputs = [
        &gpu.upload(&input)?,
        &gpu.upload(&scales)?,
        &gpu.upload(&table)?,
    ];
    let out = gpu.run(Op::HalfRmsRope { heads, dim }, &inputs, input.len())?;
    let result = gpu.read(&out, input.len())?;
    // Every row has RMS^2 = 2.5. The two halves use different values and
    // round after scaling so an accidental post-rotation cast is detectable.
    let inv = (2.5f32 + 1e-6).sqrt().recip();
    for (row, src) in input.chunks_exact(dim).enumerate() {
        let (cos, sin) = angles[row / heads];
        for i in 0..64 {
            let a = round(src[i] * inv * scales[i]);
            let b = round(src[i + 64] * inv * scales[i + 64]);
            for (offset, expected) in [
                (i, a.mul_add(cos, -b * sin)),
                (i + 64, a.mul_add(sin, b * cos)),
            ] {
                let actual = result[row * dim + offset];
                ensure!(
                    (actual - expected).abs() < 2e-6,
                    "mixed RoPE at row {row}, channel {offset}: {actual} vs {expected}"
                );
            }
        }
    }
    Ok(())
}

fn modulation<B: Backend>(gpu: &B) -> Result<()> {
    for width in [32, 2048] {
        let input = [-2., -1., 1., 2.].repeat(width * 3 / 4);
        let shift = [-0.25, 0., 0.5, -1.].repeat(width / 4);
        let scale = [2f32.powi(-11), 3. * 2f32.powi(-11), 0.25, -0.125].repeat(width / 4);
        let x = gpu.upload(&input)?;
        let params = gpu.upload(&[shift.as_slice(), scale.as_slice()].concat())?;
        for final_layer in [false, true] {
            let op = Op::HalfAda { width, final_layer };
            let y = gpu.run(op, &[&x, &params], input.len())?;
            for (i, actual) in gpu.read(&y, input.len())?.into_iter().enumerate() {
                let norm = input[i] / (2.5f32 + 1e-6).sqrt();
                let v = if final_layer { round(norm) } else { norm };
                let expected = v * round(1. + scale[i % width]) + shift[i % width];
                ensure!(
                    (expected - actual).abs() < 2e-6,
                    "{op:?} at {i}: {actual} vs {expected}"
                );
            }
        }
    }
    Ok(())
}

fn padded_attention<B: Backend>(gpu: &B) -> Result<()> {
    let (q, k, heads, dim) = (17, 512, 3, 128);
    let stride = heads * dim;
    let op = Op::HalfAttention {
        q,
        k,
        heads,
        dim,
        batch: 1,
    };
    let mut query = wave(q * stride, 11);
    for (i, row) in query.chunks_exact_mut(dim).enumerate() {
        if i % heads == 0 {
            row.fill(0.5);
        }
        row[0] = 0.;
    }
    let x = gpu.upload(&query)?;
    for active in [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511] {
        let mut keys = wave(active * stride, 9);
        for row in keys.chunks_exact_mut(stride) {
            // All active scores for head zero are negative. The first
            // logical zero must change the maximum at the correct tile.
            row[..dim].fill(-0.5);
        }
        let mut values = wave(active * stride, 19);
        keys.resize(k * stride, 0.);
        values.resize(k * stride, 0.);
        let values = gpu.upload(&values)?;
        let run = |keys: &[f32]| -> Result<Vec<f32>> {
            let out = gpu.run(op, &[&x, &gpu.upload(keys)?, &values], q * stride)?;
            gpu.read(&out, q * stride)
        };
        let sparse = run(&keys)?;
        // The last key is now nonzero and orthogonal to every query.
        // Both the maximum and denominator must stay bit-identical.
        for head in 0..heads {
            keys[(k - 1) * stride + head * dim] = 1.;
        }
        let dense = run(&keys)?;
        for (i, (a, b)) in sparse.iter().zip(dense).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "active={active} at {i}");
        }
    }
    // A V-only tail still changes PV when every key is zero.
    let zero = gpu.upload(&vec![0.; k * stride])?;
    let mut values = vec![0.; k * stride];
    values[(k - 1) * stride..].fill(16.);
    let y = gpu.run(op, &[&x, &zero, &gpu.upload(&values)?], q * stride)?;
    ensure!(gpu.read(&y, q * stride)?.iter().all(|&x| x == 16. / 512.));
    Ok(())
}

fn batched_attention<B: Backend>(gpu: &B) -> Result<()> {
    let heads = 3;
    for (q, k, dim) in [
        (17, 65, 64),
        (31, 129, 128),
        (9, 512, 128),
        (128, 128, 128),
        (31, 512, 128),
        (16, 256, 64),
    ] {
        let stride = heads * dim;
        let query = wave(2 * q * stride, 36);
        let mut keys = wave(2 * k * stride, 17);
        let mut values = wave(2 * k * stride, 33);
        if k == 512 {
            // Only batch 0 is sparse. Batch 1 must use its own nonzero extent.
            keys[19 * stride..k * stride].fill(0.);
            values[19 * stride..k * stride].fill(0.);
        }
        let run = |batch, query: &[f32], keys: &[f32], values: &[f32]| -> Result<Vec<f32>> {
            let op = Op::HalfAttention {
                q,
                k,
                heads,
                dim,
                batch,
            };
            let result = gpu.run(
                op,
                &[
                    &gpu.upload(query)?,
                    &gpu.upload(keys)?,
                    &gpu.upload(values)?,
                ],
                query.len(),
            )?;
            gpu.read(&result, query.len())
        };
        let both = run(2, &query, &keys, &values)?;
        for b in 0..2 {
            let qrows = b * q * stride..(b + 1) * q * stride;
            let krows = b * k * stride..(b + 1) * k * stride;
            let single = run(
                1,
                &query[qrows.clone()],
                &keys[krows.clone()],
                &values[krows],
            )?;
            for (i, (a, c)) in both[qrows].iter().zip(single).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    c.to_bits(),
                    "batch {b}, q={q} k={k} dim={dim}, index {i}"
                );
            }
        }
    }
    Ok(())
}

fn attention<B: Backend>(gpu: &B) -> Result<()> {
    let heads = 3;
    for dim in [64, 128] {
        let stride = heads * dim;
        for (q, k) in [
            (1, 1),
            (64, 64),
            (128, 128),
            (17, dim - 1),
            (31, dim),
            (18, dim + 1),
            (5, 512),
            (3, 513),
        ] {
            let x = wave(q * stride, 818);
            let mut keys = wave(k * stride, 667);
            let mut values = wave(k * stride, 96);
            if k == 512 {
                // The padded keys must contribute exp(0) to normalization.
                // Removing the tail would increase the result about 16x.
                keys[31 * stride..].fill(0.);
                values[31 * stride..].fill(0.);
            }
            if k == 513 {
                // Force a late change of maximum that overflows naive exp.
                keys[512 * stride..]
                    .iter_mut()
                    .zip(&x)
                    .for_each(|(z, v)| *z = *v * 128.);
            }
            let op = Op::HalfAttention {
                q,
                k,
                heads,
                dim,
                batch: 1,
            };
            let out = gpu.run(
                op,
                &[&gpu.upload(&x)?, &gpu.upload(&keys)?, &gpu.upload(&values)?],
                x.len(),
            )?;
            let out = gpu.read(&out, x.len())?;
            let to_f64 = |v: Vec<f32>| {
                v.into_iter()
                    .map(|a| f64::from(round(a)))
                    .collect::<Vec<_>>()
            };
            let (x, keys, values) = (to_f64(x), to_f64(keys), to_f64(values));
            let mut error = 0.;
            let mut norm = 0.;
            let mut max_abs = 0f64;
            for (qh, row) in out.chunks_exact(dim).enumerate() {
                let head = qh % heads * dim;
                let mut scores: Vec<f64> = (0..k)
                    .map(|key| {
                        let dot = (0..dim)
                            .map(|j| x[qh * dim + j] * keys[key * stride + head + j])
                            .sum::<f64>();
                        dot / (dim as f64).sqrt()
                    })
                    .collect();
                let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                scores.iter_mut().for_each(|s| *s = (*s - peak).exp());
                let total = scores.iter().sum::<f64>();
                for (d, &actual) in row.iter().enumerate() {
                    ensure!(
                        actual.is_finite() && round(actual) == actual,
                        "invalid {op:?} at ({qh},{d})"
                    );
                    let expected = (0..k)
                        .map(|key| scores[key] * values[key * stride + head + d])
                        .sum::<f64>()
                        / total;
                    let diff = f64::from(actual) - expected;
                    error += diff * diff;
                    norm += expected * expected;
                    max_abs = max_abs.max(diff.abs());
                }
            }
            let rel = (error / norm).sqrt();
            eprintln!("{op:?} relative RMSE {rel:.8}, maximum absolute error {max_abs:.8}");
            ensure!(
                rel <= 0.0015 && max_abs <= 0.001,
                "{op:?}: {rel}, {max_abs}"
            );
        }
    }
    Ok(())
}

fn exercise<B: Backend>(gpu: B) -> Result<()> {
    eprintln!("testing {}", gpu.device_name());
    rounding(&gpu)?;
    packed(&gpu)?;
    matrices(&gpu)?;
    dense_mixed(&gpu)?;
    gemm_gelu(&gpu)?;
    text_rotary(&gpu)?;
    half_rotary(&gpu)?;
    modulation(&gpu)?;
    if gpu.capabilities().half_attention {
        attention(&gpu)?;
        padded_attention(&gpu)?;
        batched_attention(&gpu)?;
    } else {
        eprintln!("device lacks mixed attention, checking dispatch rejection only");
        let x = gpu.upload(&[1.; 64])?;
        ensure!(
            gpu.run(
                Op::HalfAttention {
                    batch: 1,
                    q: 1,
                    k: 1,
                    heads: 1,
                    dim: 64
                },
                &[&x, &x, &x],
                64
            )
            .is_err()
        );
    }
    gpu.sync()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires real CUDA GPU"]
fn cuda_mixed() -> Result<()> {
    exercise(anima_cuda::Cuda::new(0)?)
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires real Vulkan GPU"]
fn vulkan_mixed() -> Result<()> {
    exercise(anima_vulkan::Vulkan::new(0)?)
}
