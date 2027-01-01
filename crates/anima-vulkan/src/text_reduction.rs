//! FP32 splits for the mixed text path. Precise uses the independent
//! cooperative half-input reduction in ops.rs.
//! The intervals reproduce Torch 2.10.0+cu130 on an RTX 4080 SUPER
//! with TF32 disabled. They describe the reduction order of that reference
//! device. Other drivers and GPUs can select different algorithms.
//! Reproduce the local FP32 shape scan with tests/probe_text_fp32.py.

/// The one-row GEMV and small-M kernels partition K across a subgroup.
/// A normal SGEMM with very few rows has a different reduction order.
pub(crate) fn small_lanes(m: usize, n: usize, k: usize, bias: bool) -> Option<usize> {
    match (n, k, bias, m) {
        (1024, 1024 | 2048 | 3072, false, 1) | (1024, 1024 | 4096, true, 1) => Some(32),
        (2048, 1024, false, 1) => Some(16),
        (3072, 1024, false, 1) | (4096, 1024, true, 1) => Some(8),
        (2048 | 3072, 1024, false, 2..=6) | (4096, 1024, true, 2..=4) => Some(16),
        _ => None,
    }
}

/// Return K chunk length, four-way accumulation and bias placement.
/// For unmeasured shapes use an ordinary serial FP32 dot product.
pub(crate) fn plan(m: usize, n: usize, k: usize, bias: bool, shuffle: bool) -> (usize, bool, bool) {
    if !shuffle {
        return (k, false, false);
    }
    let (splits, sliced, first) = measured(m, n, k, bias);
    (k.div_ceil(splits), sliced, first)
}

fn measured(m: usize, n: usize, k: usize, bias: bool) -> (usize, bool, bool) {
    match (n, k, bias, m) {
        (1024, 1024, false, 2..=29) => (5, true, false),
        (1024, 1024, false, 30..=32) => (10, true, false),
        (1024, 1024, false, 33..=64 | 97..=106) => (10, false, false),
        (1024, 1024, false, 65..=96 | 161..=192) => (6, false, false),
        (1024, 1024, false, 107..=128 | 193..=256 | 417..=448) => (5, false, false),
        (1024, 1024, false, 129..=160) => (2, true, false),
        (1024, 1024, false, 257..=320 | 961..=1024) => (4, false, false),
        (1024, 1024, false, 321..=384) => (3, false, false),
        (1024, 1024, false, 385..=416 | 449..=640 | 705..=960) => (2, false, false),
        (1024, 1024, false, 641..=704) => (7, false, false),
        (2048, 1024, false, 7..=16) => (4, true, false),
        (2048, 1024, false, 17..=32) => (10, false, false),
        (2048, 1024, false, 33..=128) => (5, false, false),
        (2048, 1024, false, 129..=160 | 193..=448) => (2, false, false),
        (2048, 1024, false, 161..=192 | 961..=1024) => (3, false, false),
        (2048, 1024, false, 449..=864) => (4, false, false),
        (3072, 1024, false, 7..=16) => (3, true, false),
        (3072, 1024, false, 17..=64) => (6, false, false),
        (3072, 1024, false, 65..=96 | 129..=160 | 193..=320) => (2, false, false),
        (3072, 1024, false, 97..=128 | 641..=704 | 833..=1024) => (3, false, false),
        (3072, 1024, false, 161..=192 | 321..=576) => (4, false, false),
        (1024, 2048, false, 2..=16) => (12, true, false),
        (1024, 2048, false, 17..=26) => (5, true, false),
        (1024, 2048, false, 27..=32) => (10, true, false),
        (1024, 2048, false, 33..=64 | 97..=128) => (10, false, false),
        (1024, 2048, false, 65..=96 | 161..=192) => (6, false, false),
        (1024, 2048, false, 129..=160) => (2, true, false),
        (1024, 2048, false, 193..=256 | 385..=512) => (5, false, false),
        (1024, 2048, false, 257..=320 | 513..=576 | 961..=1024) => (4, false, false),
        (1024, 2048, false, 321..=384) => (3, false, false),
        (1024, 2048, false, 577..=640 | 705..=960) => (2, false, false),
        (1024, 2048, false, 641..=704) => (7, false, false),
        (1024, 3072, false, 2..=16) => (5, true, false),
        (1024, 3072, false, 17..=32) => (10, true, false),
        (1024, 3072, false, 33..=64) => (20, false, false),
        (1024, 3072, false, 65..=128) => (10, false, false),
        (1024, 3072, false, 129..=160) => (2, true, false),
        (1024, 3072, false, 161..=192) => (6, false, false),
        (1024, 3072, false, 193..=256 | 385..=512) => (5, false, false),
        (1024, 3072, false, 257..=320 | 568..=576 | 961..=1024) => (4, false, false),
        (1024, 3072, false, 321..=384) => (3, false, false),
        (1024, 3072, false, 513..=567 | 577..=640 | 705..=960) => (2, false, false),
        (1024, 3072, false, 641..=704) => (7, false, false),
        (4096, 1024, true, 5..=32) => (1, true, false),
        (4096, 1024, true, 33..=64 | 162..=192 | 257..=320 | 449..=832 | 961..=1024) => {
            (2, false, true)
        }
        (4096, 1024, true, 65..=96) => (2, true, true),
        (4096, 1024, true, 97..=128 | 321..=448) => (3, false, true),
        (4096, 1024, true, 161 | 193..=256) => (5, false, true),
        (1024, 4096, true, 2..=8 | 18..=25) => (10, true, false),
        (1024, 4096, true, 9..=16) => (9, true, false),
        (1024, 4096, true, 17 | 33..=51) => (5, true, false),
        (1024, 4096, true, 26..=32) => (10, true, true),
        (1024, 4096, true, 52..=64) => (5, true, true),
        (1024, 4096, true, 65..=96) => (3, true, true),
        (1024, 4096, true, 97..=128 | 321..=384) => (5, false, true),
        (1024, 4096, true, 129..=160 | 385..=448) => (4, false, true),
        (1024, 4096, true, 161..=192) => (3, false, true),
        (1024, 4096, true, 193..=256) => (7, false, true),
        (1024, 4096, true, 257..=288) => (6, false, true),
        (1024, 4096, true, 289..=320) => (2, false, true),
        (1024, 4096, true, 449..=576 | 769..=832 | 961..=1024) => (10, false, true),
        (1024, 4096, true, 577..=768 | 833..=960) => (9, false, true),
        (1024, 1024, true, 2..=16) => (4, true, false),
        (1024, 1024, true, 17..=51) => (5, true, false),
        (1024, 1024, true, 52..=64) => (5, true, true),
        (1024, 1024, true, 65..=96) => (3, true, true),
        (1024, 1024, true, 97..=120 | 129..=160) => (2, true, true),
        (1024, 1024, true, 121..=128) => (2, true, false),
        (1024, 1024, true, 161..=192 | 449..=480 | 641..=704) => (3, false, true),
        (1024, 1024, true, 193..=320 | 481..=640 | 705..=960) => (2, false, true),
        (1024, 1024, true, 321..=384 | 961..=1024) => (5, false, true),
        (1024, 1024, true, 385..=448) => (4, false, true),
        _ => (1, false, false),
    }
}

#[test]
fn mixed_projections() {
    assert_eq!(plan(29, 2048, 1024, false, true), (103, false, false));
    assert_eq!(plan(7, 1024, 2048, false, true), (171, true, false));
    assert_eq!(plan(31, 1024, 4096, true, true), (410, true, true));
    assert_eq!(plan(9, 1024, 4096, true, true), (456, true, false));
    assert_eq!(plan(31, 1024, 4096, true, false), (4096, false, false));
    assert_eq!(plan(11, 67, 41, true, true), (41, false, false));
}

#[test]
fn all_text_intervals_match_fp32_scan() {
    let mut seen = std::collections::HashSet::new();
    let mut short = 0;
    for line in include_str!("../tests/fp32-splits.csv").lines().skip(1) {
        let fields = line
            .split(',')
            .map(|value| value.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        let [n, k, bias, start, end, splits, lanes, first]: [usize; 8] = fields.try_into().unwrap();
        assert!((1..=1024).contains(&start) && (start..=1024).contains(&end));
        assert!(splits > 0 && first <= bias && bias <= 1);
        for m in start..=end {
            assert!(seen.insert((m, n, k, bias)));
            let expected = (splits, lanes, first);
            let actual = if let Some(team) = small_lanes(m, n, k, bias == 1) {
                short += 1;
                (if m == 1 { 1 } else { k / 256 }, team, 0)
            } else {
                let (count, sliced, early) = measured(m, n, k, bias == 1);
                (count, if sliced { 4 } else { 1 }, usize::from(early))
            };
            assert_eq!(expected, actual, "M={m} N={n} K={k} bias={bias}");
        }
    }
    assert_eq!(seen.len(), 8192);
    assert_eq!(short, 21);
}

#[test]
#[ignore = "requires a Vulkan device with 32-lane shuffle"]
fn text_gemm_short() -> anyhow::Result<()> {
    use crate::Vulkan;
    use anima_tensor::{Backend, Op};

    let gpu = Vulkan::new(0)?;
    anyhow::ensure!(gpu.device.shuffle, "requires Vulkan subgroup shuffle");
    let mut tested = 0;
    for (n, k, bias) in [
        (1024, 1024, false),
        (2048, 1024, false),
        (3072, 1024, false),
        (1024, 2048, false),
        (1024, 3072, false),
        (4096, 1024, true),
        (1024, 4096, true),
        (1024, 1024, true),
    ] {
        // Dyadic inputs keep each product and its addition to an FP32
        // accumulator exact in f64. Round after every FMA.
        let w: Vec<_> = (0..n * k)
            .map(|i| ((i * 149 % 2039) as f32 - 1020.) / 1024.)
            .collect();
        let b: Vec<_> = (0..n).map(|i| (i % 61) as f32 / 128.).collect();
        let weights = gpu.upload(&w)?;
        let offsets = gpu.upload(&b)?;
        for m in 1..=6 {
            let Some(lanes) = small_lanes(m, n, k, bias) else {
                continue;
            };
            let x: Vec<_> = (0..m * k)
                .map(|i| ((i * 431 % 32749) as f32 - 16384.) / 16384.)
                .collect();
            let a = gpu.upload(&x)?;
            let y = if bias {
                gpu.run(
                    Op::TextBiasGemm { m, n, k },
                    &[&a, &weights, &offsets],
                    m * n,
                )?
            } else {
                gpu.run(Op::TextGemm { m, n, k }, &[&a, &weights], m * n)?
            };
            let actual = gpu.read(&y, m * n)?;
            for row in 0..m {
                for col in (0..n).step_by(17).chain([n - 1]) {
                    let width = if m == 1 { k } else { 256 };
                    let mut sum = [0f32; 32];
                    for start in (0..k).step_by(width) {
                        let mut part = [0f32; 32];
                        for j in start..start + width {
                            let lane = j % lanes;
                            let product = f64::from(x[row * k + j]) * f64::from(w[col * k + j]);
                            part[lane] = (product + f64::from(part[lane])) as f32;
                        }
                        for i in 0..lanes {
                            sum[i] += part[i];
                        }
                    }
                    if m == 1 {
                        let mut d = lanes / 2;
                        while d != 0 {
                            for i in 0..d {
                                sum[i] += sum[i + d];
                            }
                            d /= 2;
                        }
                    } else {
                        sum[0] = sum[..lanes].iter().sum();
                    }
                    let expected = if bias { sum[0] + b[col] } else { sum[0] };
                    assert_eq!(
                        actual[row * n + col],
                        expected,
                        "M={m} N={n} K={k} ({row},{col})"
                    );
                }
            }
            tested += 1;
        }
    }
    assert_eq!(tested, 21);
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn text_gemm_tails() -> anyhow::Result<()> {
    use crate::Vulkan;
    use anima_tensor::{Backend, Op};

    let gpu = Vulkan::new(0)?;
    // Include partial output tiles, incomplete last groups of eight
    // products, a split at K=103 and both placements of the bias.
    for (m, n, k, bias) in [
        (1, 1, 1, true),
        (17, 67, 41, false),
        (31, 63, 33, true),
        (29, 2048, 1024, false),
        (29, 1024, 1024, false),
        (31, 1024, 4096, true),
        (9, 1024, 4096, true),
    ] {
        let values = |len: usize, factor| {
            (0..len)
                .map(|v| ((v * factor % 251) as f32 - 125.) / 113.)
                .collect::<Vec<_>>()
        };
        let x = values(m * k, 11usize);
        let w = values(n * k, 79);
        let b = values(n, 41);
        let a = gpu.upload(&x)?;
        let weights = gpu.upload(&w)?;
        let out = if bias {
            gpu.run(
                Op::TextBiasGemm { m, n, k },
                &[&a, &weights, &gpu.upload(&b)?],
                m * n,
            )?
        } else {
            gpu.run(Op::TextGemm { m, n, k }, &[&a, &weights], m * n)?
        };
        let result = gpu.read(&out, m * n)?;
        let (width, sliced, first) = plan(m, n, k, bias, gpu.device.shuffle);
        for row in [0, m / 2, m - 1] {
            for col in (0..n).step_by(13).chain([n - 1]) {
                let mut sum = if first { b[col] } else { 0. };
                for split in (0..k).step_by(width) {
                    let mut acc = [0f32; 4];
                    for j in split..k.min(split + width) {
                        let lane = if sliced { (j - split) / 8 % 4 } else { 0 };
                        // The Windows software fmaf fallback differs from
                        // a fused GPU instruction on cancellation. The
                        // FP32 product is exact in f64. Round each FMA
                        // back to FP32 before feeding the next product.
                        let product = f64::from(x[row * k + j]) * f64::from(w[col * k + j]);
                        acc[lane] = (product + f64::from(acc[lane])) as f32;
                    }
                    sum += (acc[0] + acc[1]) + (acc[2] + acc[3]);
                }
                if bias && !first {
                    sum += b[col];
                }
                assert_eq!(
                    result[row * n + col],
                    sum,
                    "M={m} N={n} K={k} ({row},{col})"
                );
            }
        }
    }
    Ok(())
}
