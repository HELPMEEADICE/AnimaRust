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
    assert!(
        gpu.read(&out, m * n + 1).is_err(),
        "padding must stay private"
    );
    Ok(())
}

// Validate the order of summation, including Tensor Core accumulation.
// A sequential CPU dot has a different rounding sequence on long rows.
fn split_gemm(gpu: &Vulkan) -> Result<()> {
    let (m, n, k) = (29, 1024, 2048);
    let x = sequence(m * k);
    let w = sequence(n * k);
    let eval = |start: usize, width: usize| -> Result<Vec<f32>> {
        let columns = |v: &[f32]| {
            v.chunks_exact(k)
                .flat_map(|row| row[start..start + width].iter().copied())
                .collect::<Vec<_>>()
        };
        let a = gpu.upload(&columns(&x))?;
        let b = gpu.weight(
            &columns(&w)
                .into_iter()
                .map(f16::from_f32)
                .collect::<Vec<_>>(),
        )?;
        let out = gpu.run(Op::Gemm { m, n, k: width }, &[&a, &b], m * n)?;
        gpu.read(&out, m * n)
    };
    let first = eval(0, k / 2)?;
    let second = eval(k / 2, k / 2)?;
    let full = eval(0, k)?;
    for ((a, b), actual) in first.into_iter().zip(second).zip(full) {
        assert_eq!(a + b, actual);
    }
    Ok(())
}

fn timestep_projection(gpu: &Vulkan, n: usize, k: usize, lanes: usize) -> Result<()> {
    let x = sequence(k);
    let w = sequence(n * k)
        .into_iter()
        .map(f16::from_f32)
        .collect::<Vec<_>>();
    let out = gpu.run(
        Op::Gemm { m: 1, n, k },
        &[&gpu.upload(&x)?, &gpu.weight(&w)?],
        n,
    )?;
    let output = gpu.read(&out, n)?;
    let rounded = x
        .into_iter()
        .map(|v| f16::from_f32(v).to_f32())
        .collect::<Vec<_>>();
    for (row, y) in w.chunks_exact(k).zip(output) {
        let mut parts = [0.0f32; 32];
        for (i, (a, b)) in row.iter().zip(&rounded).enumerate() {
            let index = if k == 256 { i / 32 } else { i % lanes };
            parts[index] += a.to_f32() * b;
        }
        let mut step = lanes / 2;
        while step > 0 {
            for i in 0..step {
                parts[i] += parts[i + step];
            }
            step /= 2;
        }
        assert_eq!(y, parts[0]);
    }
    Ok(())
}

fn fp8(gpu: &Vulkan, e5m2: bool) -> Result<()> {
    // Identity input exposes each finite FP8 code separately. Three channels
    // exercise scaling before rounding, including odd-sized output tiles.
    let decode = |byte: u8| {
        if e5m2 {
            return f16::from_bits((byte as u16) << 8).to_f32();
        }
        let e = (byte >> 3) & 15;
        let f = byte & 7;
        let magnitude = match (e, f) {
            (15, 7) => f32::NAN,
            (0, _) => f as f32 / 512.,
            _ => (8 + f) as f32 * 2f32.powi(e as i32 - 10),
        };
        if byte & 128 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    let k = 256;
    let scales = [1.0, 0.375, 0.123456];
    let n = scales.len();
    let identity = (0..k * k)
        .map(|i| if i / k == i % k { 1. } else { 0. })
        .collect::<Vec<_>>();
    let mut expected = vec![0.; k * n];
    let mut codes = Vec::with_capacity(k * n);
    for (row, &scale) in scales.iter().enumerate() {
        for col in 0..k {
            let b = (col + row * 17) as u8;
            let byte = if decode(b).is_finite() { b } else { 0 };
            codes.push(byte);
            expected[col * n + row] = f16::from_f32(decode(byte) * scale).to_f32();
        }
    }
    let packed = codes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f16::from_le_bytes([pair[0], pair[1]]))
        .collect::<Vec<_>>();
    let out = gpu.run(
        Op::Fp8 { m: k, n, k, e5m2 },
        &[
            &gpu.upload(&identity)?,
            &gpu.weight(&packed)?,
            &gpu.upload(&scales)?,
        ],
        k * n,
    )?;
    check(&gpu.read(&out, k * n)?, &expected, 0.);
    Ok(())
}

fn int8(gpu: &Vulkan, group: usize) -> Result<()> {
    let (m, n, k) = (16, 16, 512);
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
    let scales = std::array::from_fn::<_, 16, _>(|i| (i + 1) as f32 / 2000.);
    let packed = w
        .as_chunks::<2>()
        .0
        .iter()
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

// Multiply identity by packed blocks. Every code and metadata field is
// independently generated here, so no GPU output is used to set expectations.
fn ggml(gpu: &Vulkan, ty: u32) -> Result<()> {
    let (n, k) = (16, 256);
    let mut bytes = Vec::new();
    let mut expected = vec![0.; k * n];
    let identity = (0..k * k)
        .map(|i| if i / k == i % k { 1. } else { 0. })
        .collect::<Vec<_>>();
    for row in 0..n {
        let scale = (row + 1) as f32 / 1024.;
        let add_scale = |bytes: &mut Vec<u8>| bytes.extend(f16::from_f32(scale).to_le_bytes());
        if ty == 8 {
            for g in 0..8 {
                add_scale(&mut bytes);
                for j in g * 32..(g + 1) * 32 {
                    let code = (j * 113 + row) as i8;
                    bytes.push(code as u8);
                    expected[j * n + row] = scale * code as f32;
                }
            }
        } else if ty == 14 {
            let mut block = [0u8; 208];
            for j in 0..k {
                let group = j / 16;
                let factor = (group * 53) as i8;
                let q = ((j * 71 + row) % 64) as u8;
                block[192 + group] = factor as u8;
                block[j / 128 * 64 + j % 64] |= (q & 15) << (j / 64 % 2 * 4);
                block[128 + j / 128 * 32 + j % 32] |= (q >> 4) << (j / 32 % 4 * 2);
                expected[j * n + row] = scale * factor as f32 * (q as f32 - 32.);
            }
            bytes.extend(block);
            add_scale(&mut bytes);
        } else {
            add_scale(&mut bytes);
            bytes.extend(f16::from_f32(0.25).to_le_bytes());
            let mut meta = [0u8; 12];
            let mut high = [0u8; 32];
            let mut low = [0u8; 128];
            for g in 0..8 {
                let sc = ((g * 13 + row) % 64) as u8;
                let min = ((g * 47 + row) % 64) as u8;
                if g < 4 {
                    meta[g] = sc;
                    meta[g + 4] = min;
                } else {
                    meta[g - 4] |= (sc >> 4) << 6;
                    meta[g] |= (min >> 4) << 6;
                    meta[g + 4] = (sc & 15) | (min << 4);
                }
                for (l, b) in high.iter_mut().enumerate() {
                    let q = ((l * 7 + g) % if ty == 13 { 32 } else { 16 }) as u8;
                    low[g / 2 * 32 + l] |= (q & 15) << (g % 2 * 4);
                    *b |= (q >> 4) << g;
                    expected[(g * 32 + l) * n + row] =
                        scale * sc as f32 * q as f32 - 0.25 * min as f32;
                }
            }
            bytes.extend(meta);
            if ty == 13 {
                bytes.extend(high);
            }
            bytes.extend(low);
        }
    }
    let packed = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|a| f16::from_le_bytes([a[0], a[1]]))
        .collect::<Vec<_>>();
    let out = gpu.run(
        Op::Ggml { m: k, n, k, ty },
        &[&gpu.upload(&identity)?, &gpu.weight(&packed)?],
        k * n,
    )?;
    expected
        .iter_mut()
        .for_each(|v| *v = f16::from_f32(*v).to_f32());
    check(&gpu.read(&out, k * n)?, &expected, 0.);
    Ok(())
}

fn attention(gpu: &Vulkan, dim: usize, causal: bool, q: usize, k: usize, kv: usize) -> Result<()> {
    let heads = 4;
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

// Zero queries give a uniform distribution over each causal prefix. Three
// heads leave an incomplete four-subgroup workgroup for odd row counts.
fn causal_prefix(gpu: &Vulkan, n: usize) -> Result<()> {
    let heads = 3;
    let q = gpu.upload(&vec![0.; n * heads * 128])?;
    let k = gpu.upload(&sequence(n * 128))?;
    let mut values = vec![0.; n * 128];
    for i in 0..n {
        values[i * 128 + i % 128] = 1.;
    }
    let y = gpu.run(
        Op::Attention {
            q: n,
            k: n,
            heads,
            kv: 1,
            dim: 128,
            causal: true,
        },
        &[&q, &k, &gpu.upload(&values)?],
        n * heads * 128,
    )?;
    for (row, actual) in gpu
        .read(&y, n * heads * 128)?
        .as_chunks::<128>()
        .0
        .iter()
        .enumerate()
    {
        let count = row / heads + 1;
        let mut expected = [0.; 128];
        for (channel, value) in expected.iter_mut().enumerate() {
            *value = count.saturating_sub(channel).div_ceil(128) as f32 / count as f32;
        }
        check(actual, &expected, 1e-7);
    }
    Ok(())
}

fn norm(gpu: &Vulkan, width: usize, ada: bool) -> Result<()> {
    let x = sequence(7 * width);
    let w = sequence(if ada { 3 * width } else { width });
    let mut expected = Vec::with_capacity(x.len());
    for row in x.chunks_exact(width) {
        let mean = if ada {
            row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64
        } else {
            0.0
        };
        let variance = row
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / width as f64;
        for (i, &v) in row.iter().enumerate() {
            let y = ((f64::from(v) - mean) / (variance + 1e-6).sqrt()) as f32;
            expected.push(if ada {
                y * (1.0 + w[i + width]) + w[i]
            } else {
                y * w[i]
            });
        }
    }
    let op = if ada {
        Op::Ada { width }
    } else {
        Op::Rms { width, eps: 1e-6 }
    };
    let out = gpu.run(op, &[&gpu.upload(&x)?, &gpu.upload(&w)?], x.len())?;
    check(&gpu.read(&out, x.len())?, &expected, 3e-6);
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
    let phases = sequence(3 * 64);
    let table = gpu.spatial_angles(&phases)?;
    check(
        &gpu.read(&table, 3 * 128)?,
        &anima_tensor::spatial_table(&phases)?,
        1e-6,
    );
    let y = gpu.time_features(1.0)?;
    let time = gpu.read(&y, 2048)?;
    check(&[time[0], time[1024]], &[1f32.cos(), 1f32.sin()], 1e-6);
    let len = 3 * 2 * 128;
    let x = gpu.upload(&sequence(len))?;
    let w = gpu.upload(&sequence(128))?;
    let rms = gpu.run(
        Rms {
            width: 128,
            eps: 1e-6,
        },
        &[&x, &w],
        len,
    )?;
    let rot = gpu.run(Rope { heads: 2, dim: 128 }, &[&rms, &table], len)?;
    let fused = gpu.run(RmsRope { heads: 2, dim: 128 }, &[&x, &w, &table], len)?;
    check(&gpu.read(&fused, len)?, &gpu.read(&rot, len)?, 2e-6);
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
        let gpu = Vulkan::with_precision(index, false)?;
        eprintln!("Cooperative matrix: {}", gpu.cooperative_matrix());
        eprintln!("Available {} MiB", gpu.available_bytes().unwrap() >> 20);
        point(&gpu)?;
        for width in [7, 64, 128, 260, 512, 1024, 2048] {
            norm(&gpu, width, false)?;
            norm(&gpu, width, true)?;
        }
        int8(&gpu, 0)?;
        int8(&gpu, 256)?;
        fp8(&gpu, false)?;
        fp8(&gpu, true)?;
        for ty in [8, 12, 13, 14] {
            ggml(&gpu, ty)?;
        }
        gemm(&gpu, 67, 71, 63)?;
        gemm(&gpu, 80, 96, 128)?;
        gemm(&gpu, 128, 128, 128)?;
        gemm(&gpu, 7, 128, 64)?;
        gemm(&gpu, 17, 128, 68)?;
        if gpu.cooperative_matrix() {
            split_gemm(&gpu)?;
        }
        if gpu.compensated_attention(64) {
            timestep_projection(&gpu, 2048, 2048, 16)?;
            timestep_projection(&gpu, 256, 2048, 32)?;
            timestep_projection(&gpu, 4096, 256, 8)?;
        }
        gemm(&gpu, 65, 64, 64)?;
        gemm(&gpu, 1, 256, 1024)?;
        for (seq, dim, theta) in [(29, 128, 1e6_f32), (31, 64, 1e4_f32)] {
            let table = gpu.text_rope(seq, dim, theta)?;
            let mut expected = vec![0.; seq * dim];
            for (pos, row) in expected.chunks_exact_mut(dim).enumerate() {
                for i in 0..dim / 2 {
                    let phase = pos as f64 / f64::from(theta).powf((2 * i) as f64 / dim as f64);
                    row[i] = phase.cos() as f32;
                    row[i + dim / 2] = phase.sin() as f32;
                }
            }
            check(&gpu.read(&table, seq * dim)?, &expected, 4e-6);
        }
        for n in [16, 17, 29, 32, 33] {
            attention(&gpu, 128, true, n, n, 2)?;
        }
        for d in [7, 64, 128, 384] {
            eprintln!("Testing attention {d}");
            attention(&gpu, d, true, 7, 7, 2)?;
            attention(&gpu, d, false, 7, 13, 2)?;
        }
        // Four queries by two keys with independent checks for both tails.
        for (q, k) in [(12, 18), (13, 18), (12, 19), (32, 256)] {
            attention(&gpu, 128, false, q, k, 2)?;
        }
        for (q, k) in [(1, 1), (31, 29), (32, 64), (64, 63), (65, 65)] {
            attention(&gpu, 64, false, q, k, 4)?;
        }
        for (q, k) in [(17, 65), (31, 128), (16, 129), (19, 384)] {
            attention(&gpu, 128, false, q, k, 4)?;
        }
        assert!(gpu.dpm_coefficients(&[1., 0.]).is_err());
        if let Some(coeff) =
            gpu.dpm_coefficients(&[1., f32::from_bits(0x3f729225), f32::from_bits(0x3f61fe60)])?
        {
            check(&coeff[1], &[0.9316603, 0.06833971, 0.65685254], 1e-6);
        }
        match Vulkan::with_precision(index, true) {
            Ok(precise) => {
                assert!(precise.compensated_attention(128));
                attention_tail(&precise)?;
                attention_padding(&precise)?;
                for n in [33, 687, 1024] {
                    causal_prefix(&precise, n)?;
                }
                attention(&precise, 128, true, 137, 137, 2)?;
                for (q, k) in [(65, 64), (17, 687), (781, 65)] {
                    attention(&precise, 64, false, q, k, 4)?;
                }
                for (q, k) in [(17, 65), (31, 128), (16, 129), (19, 384)] {
                    attention(&precise, 128, false, q, k, 4)?;
                }
            }
            Err(e) => ensure!(e.to_string().contains("precise Vulkan mode"), "{e}"),
        }
        let keep = gpu.upload(&[4., 5., 7.])?;
        gpu.trim()?;
        assert_eq!(gpu.read(&keep, 3)?, [4., 5., 7.]);
        let peak = gpu.memory().1;
        drop(keep);
        gpu.trim()?;
        assert_eq!(gpu.memory(), (0, peak));
    }
    Ok(())
}
// One strong key and a group of extremely small probabilities. Scaling
// all probabilities together turns the second group's FP16 inputs into
// zeros, even though their contribution remains representable in FP32.
fn attention_tail(gpu: &Vulkan) -> Result<()> {
    let mut q = vec![0.; 128];
    let mut k = vec![0.; 16 * 128];
    let mut v = vec![0.; 16 * 128];
    q[0] = 8.;
    for j in 1..16 {
        k[j * 128] = -38.;
    }
    v[8 * 128] = 1.;
    let out = gpu.run(
        Op::Attention {
            q: 1,
            k: 16,
            heads: 1,
            kv: 1,
            dim: 128,
            causal: false,
        },
        &[&gpu.upload(&q)?, &gpu.upload(&k)?, &gpu.upload(&v)?],
        128,
    )?;
    let actual = gpu.read(&out, 128)?;
    let expected = (-304.0f32 / 128.0f32.sqrt()).exp();
    check(&actual[..1], &[expected], expected * 2e-5);
    check(&actual[1..], &[0.; 127], 0.);
    Ok(())
}

// Add a key orthogonal to all queries to force the full path without
// changing any score. Compare all outputs, including all-negative logits.
fn attention_padding(gpu: &Vulkan) -> Result<()> {
    let mut q = vec![0.; 3 * 128];
    q[0] = -8.;
    q[128] = 16.;
    let q = gpu.upload(&q)?;
    for active in [0, 31, 32, 33, 127, 128, 129] {
        let mut k = vec![0.; 512 * 128];
        let mut v = vec![0.; 512 * 128];
        for i in 0..active {
            k[i * 128] = 0.5 + (i % 3) as f32;
            v[i * 128] = 1. + (i % 7) as f32;
        }
        if active == 33 {
            k[32 * 128] = 0.;
        }
        let v = gpu.upload(&v)?;
        let evaluate = |keys: &[f32]| -> Result<Vec<f32>> {
            let out = gpu.run(
                Op::Attention {
                    q: 3,
                    k: 512,
                    heads: 1,
                    kv: 1,
                    dim: 128,
                    causal: false,
                },
                &[&q, &gpu.upload(keys)?, &v],
                3 * 128,
            )?;
            gpu.read(&out, 3 * 128)
        };
        let sparse = evaluate(&k)?;
        k[511 * 128 + 1] = 1.;
        let dense = evaluate(&k)?;
        assert_eq!(sparse, dense, "active prefix {active}");
        if active > 0 {
            assert!(sparse[0] > 0. && sparse[128] > 0.);
        }
    }
    Ok(())
}
