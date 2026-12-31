//! Exercise real devices. No automatic fallback to a software Vulkan device.
use anima_tensor::{Backend, Op};
use anima_vulkan::{Vulkan, devices};
use anyhow::{Result, ensure};
use half::f16;

fn sequence(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 13 % 97) as f32 - 48.) / 41.).collect()
}

fn check(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "index {i}, got {a}, expected {b} ± {tol}"
        );
    }
}

fn gemm(gpu: &Vulkan, m: usize, n: usize, k: usize) -> Result<()> {
    let x = sequence(m * k);
    let w = sequence(n * k)
        .into_iter()
        .map(f16::from_f32)
        .collect::<Vec<_>>();
    let mut expected = Vec::new();
    for row in x.chunks_exact(k) {
        for col in w.chunks_exact(k) {
            expected.push(
                row.iter()
                    .zip(col)
                    .map(|(&a, &b)| f16::from_f32(a).to_f32() * b.to_f32())
                    .sum(),
            );
        }
    }
    let out = gpu.run(
        Op::Gemm { m, n, k },
        &[&gpu.upload(&x)?, &gpu.weight(&w)?],
        m * n,
    )?;
    check(&gpu.read(&out, m * n)?, &expected, 2e-4);
    Ok(())
}

fn int8(gpu: &Vulkan, group: usize) -> Result<()> {
    let (m, n, k) = (3, 5, 512);
    let mut x = sequence(m * k);
    let input = gpu.upload(&x)?;
    if group == 256 {
        for tile in x.chunks_exact_mut(group) {
            let mut stride = 1;
            while stride < group {
                for chunk in tile.chunks_exact_mut(4 * stride) {
                    for i in 0..stride {
                        let vals: [f32; 4] = std::array::from_fn(|j| chunk[i + j * stride]);
                        let sum = vals.iter().sum::<f32>();
                        for j in 0..4 {
                            chunk[i + j * stride] = sum - 2. * vals[3 - j];
                        }
                    }
                }
                stride *= 4;
            }
            tile.iter_mut().for_each(|v| *v /= 16.);
        }
    }
    let w = (0..n * k).map(|i| (i * 23) as i8).collect::<Vec<_>>();
    let scales = [0.005, 0.007, 0.009, 0.001, 0.0125];
    let packed = w
        .chunks_exact(2)
        .map(|a| f16::from_le_bytes([a[0] as u8, a[1] as u8]))
        .collect::<Vec<_>>();
    let mut expected = Vec::new();
    for row in x.chunks_exact(k) {
        for (col, &scale) in w.chunks_exact(k).zip(&scales) {
            expected.push(
                row.iter()
                    .zip(col)
                    .map(|(&a, &b)| {
                        f16::from_f32(a).to_f32() * f16::from_f32(b as f32 * scale).to_f32()
                    })
                    .sum(),
            );
        }
    }
    let out = gpu.run(
        Op::Int8 { m, n, k, group },
        &[&input, &gpu.weight(&packed)?, &gpu.upload(&scales)?],
        m * n,
    )?;
    check(&gpu.read(&out, m * n)?, &expected, 2e-4);
    Ok(())
}

fn attention(gpu: &Vulkan, dim: usize, causal: bool) -> Result<()> {
    let (q, k, heads, kv) = (7, if causal { 7 } else { 13 }, 4, 2);
    let x = sequence(q * heads * dim);
    let y = sequence(k * kv * dim);
    let mut z = y.clone();
    z.reverse();
    let mut expected = Vec::new();
    for (row, query) in x.chunks_exact(dim).enumerate() {
        let mut scores = Vec::new();
        let count = if causal { row / heads + 1 } else { k };
        let kv_head = (row % heads) / (heads / kv);
        for j in 0..count {
            let idx = (j * kv + kv_head) * dim;
            let dot = query
                .iter()
                .zip(&y[idx..idx + dim])
                .map(|(&a, &b)| a * b)
                .sum::<f32>();
            scores.push((dot / (dim as f32).sqrt()).exp());
        }
        let normalizer = scores.iter().sum::<f32>();
        for d in 0..dim {
            expected.push(
                scores
                    .iter()
                    .enumerate()
                    .map(|(j, &score)| score * z[(j * kv + kv_head) * dim + d] / normalizer)
                    .sum(),
            );
        }
    }
    let out = gpu.run(
        Op::Attention {
            q,
            k,
            heads,
            kv,
            dim,
            causal,
        },
        &[&gpu.upload(&x)?, &gpu.upload(&y)?, &gpu.upload(&z)?],
        x.len(),
    )?;
    check(&gpu.read(&out, x.len())?, &expected, 2e-5);
    Ok(())
}

fn point(gpu: &Vulkan) -> Result<()> {
    use Op::*;
    let a = gpu.upload(&[1., 2., 3., 4.])?;
    let b = gpu.upload(&[1., -1., 1., -1.])?;
    let z = gpu.upload(&[1., 2., 3., 4., 5., 6.])?;
    let run = |op, args: &[&_], expected: &[f32]| -> Result<()> {
        let out = gpu.run(op, args, expected.len())?;
        check(&gpu.read(&out, expected.len())?, expected, 1e-5);
        Ok(())
    };
    run(
        Add {
            width: 2,
            alpha: -0.25,
        },
        &[&a, &b],
        &[0.75, 2.25, 2.75, 4.25],
    )?;
    run(Gate { width: 2 }, &[&a, &b, &z], &[6., -4., 8., -2.])?;
    run(
        Silu,
        &[&b],
        &[0.7310586, -0.26894143, 0.7310586, -0.26894143],
    )?;
    run(
        Swiglu,
        &[&b, &b],
        &[0.7310586, 0.26894143, 0.7310586, 0.26894143],
    )?;
    run(Gelu, &[&b], &[0.8413447, -0.1586553, 0.8413447, -0.1586553])?;
    run(Rope { heads: 2, dim: 2 }, &[&a, &b], &[3., 1., 7., 1.])?;
    run(
        Rms {
            width: 2,
            eps: 1e-6,
        },
        &[&a, &b],
        &[0.6324555, -1.264911, 0.8485281, -1.1313708],
    )?;
    run(Ada { width: 2 }, &[&a, &b], &[-1., -1., -1., -1.])?;
    run(
        Slice {
            stride: 3,
            start: 1,
            width: 2,
        },
        &[&z],
        &[2., 3., 5., 6.],
    )?;
    run(
        Im2Col {
            h: 2,
            w: 2,
            c: 1,
            factor: 2,
            offset: 1,
        },
        &[&a],
        &[
            0., 0., 0., 1., 1., 2., 1., 1., 2., 0., 0., 0., 1., 2., 2., 1., 2., 2.,
        ],
    )?;
    let cat = gpu.concat(&[(&a, 3), (&b, 2)])?;
    check(&gpu.read(&cat, 5)?, &[1., 2., 3., 1., -1.], 0.);
    assert!(gpu.run(Silu, &[&a], 5).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn full_compute() -> Result<()> {
    let gpus = devices()?;
    ensure!(!gpus.is_empty());
    for (index, name) in gpus.iter().enumerate() {
        eprintln!("Vulkan {index} {name}");
        let gpu = Vulkan::new(index)?;
        point(&gpu)?;
        int8(&gpu, 0)?;
        int8(&gpu, 256)?;
        gemm(&gpu, 67, 71, 63)?;
        gemm(&gpu, 1, 256, 1024)?;
        for d in [7, 64, 128, 384] {
            attention(&gpu, d, true)?;
            attention(&gpu, d, false)?;
        }
    }
    Ok(())
}
