use crate::{Buf, LegacyAlignment, Vulkan, memory::Kind};
use anima_tensor::{Backend, Op, VulkanLargeEpilogues};
use anyhow::{Context, Result, ensure};
use half::f16;

fn grid(count: usize) -> [u32; 3] {
    let width = count.min(65535);
    [width as u32, count.div_ceil(width) as u32, 1]
}

// No edge predicates, output padding or split-K workspace in this shader.
fn gemm128_shape(m: usize, n: usize, k: usize) -> bool {
    m >= 512
        && n >= 512
        && k > 0
        && m.is_multiple_of(128)
        && n.is_multiple_of(128)
        && k.is_multiple_of(32)
}

// Only full, unsplit 128x128 DiT expansion tiles. Both CFG branches
// are already present in M. The model requests GemmGelu only when all
// weights are dense and neither bias nor online deltas are pending.
fn gelu128_shape(m: usize, n: usize, k: usize) -> bool {
    matches!(m, 512 | 768 | 1024 | 1536 | 2048) && (n, k) == (8192, 2048)
}

// B1 and B2 projections of 48x48 and 64x64 patch grids. Cross K/V
// projections, text and the rectangular 3952/7904-row cases stay separate.
fn large_dit_rows(m: usize) -> bool {
    VulkanLargeEpilogues::ROWS.contains(&m)
}

fn round128_shape(m: usize, n: usize, k: usize, large: bool) -> bool {
    (n, k) == (2048, 2048) && (m == 2048 || (large && large_dit_rows(m)))
}

fn expansion_shape(m: usize, n: usize, k: usize, large: bool) -> bool {
    gelu128_shape(m, n, k) || (large && large_dit_rows(m) && (n, k) == (8192, 2048))
}

fn mod2_shape(m: usize, n: usize, k: usize) -> bool {
    m == 2 && matches!((n, k), (256, 2048) | (6144, 256))
}

#[test]
fn mod2_only_accepts_batched_modulation_shapes() {
    assert!(mod2_shape(2, 256, 2048));
    assert!(mod2_shape(2, 6144, 256));
    for (m, n, k) in [
        (1, 256, 2048),
        (3, 6144, 256),
        (2, 256, 256),
        (2, 6144, 2048),
        (2, 4096, 256),
        (2, 2048, 2048),
    ] {
        assert!(!mod2_shape(m, n, k));
    }
}

#[test]
#[ignore = "requires NVIDIA cooperative matrices, opt in with ANIMA_VK_MOD2=1 outside 0x2702"]
fn mod2_matches_cooperative_bits() -> Result<()> {
    let gpu = Vulkan::with_precision(0, false)?;
    if !gpu.device.mod2 && std::env::var_os("ANIMA_VK_MOD2").is_none_or(|v| v != "1") {
        eprintln!("SKIP mod2: not enabled on {}", gpu.device.name);
        return Ok(());
    }
    ensure!(
        gpu.device.mod2,
        "requested mod2 unavailable on {}",
        gpu.device.name
    );
    let signal = |i: usize| {
        let v = (i as u32).wrapping_mul(0x9e37_79b9);
        let v = (v ^ (v >> 16)).wrapping_mul(0x85eb_ca6b);
        (v as i32 >> 16) as f32 / 32768.
    };
    for (n, k) in [(256, 2048), (6144, 256)] {
        // The two rows in normal CFG have identical time inputs. Distinct
        // rows and endpoint selectors expose row aliasing and tail mistakes.
        let mut input = (0..2 * k).map(signal).collect::<Vec<_>>();
        input[0] = 1.;
        input[k] = -2.;
        input[k - 1] = -0.5;
        input[2 * k - 1] = 0.25;
        let mut weights = (0..n * k)
            .map(|i| f16::from_f32(signal(i + 71)))
            .collect::<Vec<_>>();
        weights[..2 * k].fill(f16::ZERO);
        weights[0] = f16::ONE;
        weights[2 * k - 1] = f16::ONE;
        let x = gpu.upload(&input)?;
        let w = gpu.weight(&weights)?;
        let args = [&x, &w];
        let baseline = gpu.run(Op::Gemm { m: 2, n, k }, &args, 2 * n)?;
        let candidate = gpu.run(Op::MixedGemm { m: 2, n, k }, &args, 2 * n)?;
        // The two kernels reserve different physical row counts. Refuse to
        // pass if both dispatches silently selected the generic pipeline.
        ensure!(baseline.0.data.size == 64 * n as u64 * 4);
        ensure!(candidate.0.data.size == 16 * n as u64 * 4);
        let expected = gpu.read(&baseline, 2 * n)?;
        let actual = gpu.read(&candidate, 2 * n)?;
        assert_eq!(&actual[..2], &[1., -0.5]);
        assert_eq!(&actual[n..n + 2], &[-2., 0.25]);
        for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "mod2 N={n} K={k} at ({}, {})",
                i / n,
                i % n
            );
        }
        eprintln!("mod2 N={n} K={k}: {} FP32 words matched", actual.len());
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA cooperative matrices, opt in with ANIMA_VK_ROUND_GEMM=1 outside 0x2702"]
fn round128_matches_separate_fp32_bits() -> Result<()> {
    let gpu = Vulkan::with_precision(0, false)?;
    if !gpu.device.round_gemm && std::env::var_os("ANIMA_VK_ROUND_GEMM").is_none_or(|v| v != "1") {
        eprintln!("SKIP round128: not enabled on {}", gpu.device.name);
        return Ok(());
    }
    check_round128(&gpu, 2048)
}

#[cfg(test)]
fn check_round128(gpu: &Vulkan, m: usize) -> Result<()> {
    let (n, k) = (2048, 2048);
    let signal = |i: usize| {
        let v = (i as u32).wrapping_mul(0x9e37_79b9);
        let v = (v ^ (v >> 16)).wrapping_mul(0x85eb_ca6b);
        (v as i32 >> 16) as f32 / 32768.
    };
    let mut input = (0..m * k).map(signal).collect::<Vec<_>>();
    let mut weights = (0..n * k)
        .map(|i| f16::from_f32(signal(i + 71) / 8.))
        .collect::<Vec<_>>();
    // The first eight columns exercise ties of both parities, subnormals,
    // signed zeros and the overflow boundary, with ordinary finite inputs.
    // All other columns are dense to check every step of the K reduction.
    for (i, row) in input.chunks_exact_mut(k).enumerate() {
        let sign = if i % 2 == 0 { 1. } else { -1. };
        row[0] = sign;
        row[1] = sign;
        row[k - 1] = sign / 4096.;
    }
    weights[..8 * k].fill(f16::ZERO);
    weights[0] = f16::ONE;
    weights[k] = f16::ONE;
    weights[k + 1] = f16::from_f32(1. / 2048.);
    weights[2 * k] = f16::ONE;
    weights[2 * k + 1] = f16::from_f32(3. / 2048.);
    weights[4 * k - 1] = f16::from_f32(1. / 4096.);
    weights[5 * k - 1] = f16::from_f32(1. / 8192.);
    weights[6 * k - 1] = f16::from_f32(3. / 8192.);
    weights[6 * k] = f16::MAX;
    weights[6 * k + 1] = f16::from_f32(15.);
    weights[7 * k] = f16::MAX;
    weights[7 * k + 1] = f16::from_f32(16.);
    let x = gpu.upload(&input)?;
    let w = gpu.weight(&weights)?;
    let shape = [m, n, k];
    let candidate = gpu
        .try_rounded_gemm(&x, &w, shape)?
        .context("requested round128 unavailable on this device")?;
    ensure!(gpu.try_rounded_gemm(&x, &w, [1024, n, k])?.is_none());
    ensure!(gpu.try_rounded_gemm(&w, &x, shape).is_err());
    ensure!(
        gpu.try_rounded_gemm(&gpu.upload(&[1.])?, &w, shape)
            .is_err()
    );
    let raw = gpu.run(Op::MixedGemm { m, n, k }, &[&x, &w], m * n)?;
    let separate = gpu.run(Op::RoundF16, &[&raw], m * n)?;
    let expected = gpu.read(&separate, m * n)?;
    let actual = gpu.read(&candidate, m * n)?;
    for (j, bits) in [0x3c00, 0x3c00, 0x3c02, 1, 0, 2, 0x7bff, 0x7c00]
        .into_iter()
        .enumerate()
    {
        assert_eq!(actual[j].to_bits(), f16::from_bits(bits).to_f32().to_bits());
        assert_eq!(
            actual[n + j].to_bits(),
            f16::from_bits(bits | 0x8000).to_f32().to_bits()
        );
    }
    for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "round128 at ({}, {})",
            i / n,
            i % n
        );
    }
    eprintln!("round128 M={m}: {} FP32 words matched", actual.len());
    Ok(())
}

#[test]
fn gelu128_requires_complete_dit_expansion_tiles() {
    for m in [512, 768, 1024, 1536, 2048] {
        assert!(gelu128_shape(m, 8192, 2048) && gemm128_shape(m, 8192, 2048));
    }
    for m in [0, 384, 511, 513, 687, 781, 2049] {
        assert!(!gelu128_shape(m, 8192, 2048));
    }
    assert!(!gelu128_shape(2048, 2048, 8192));
    assert!(!gelu128_shape(2048, 8192, 1024));
}

#[test]
#[ignore = "requires Vulkan NVIDIA cooperative matrices, opt in with ANIMA_VK_FUSED_GELU=1 outside 0x2702"]
fn gelu128_matches_separate_half_bits() -> Result<()> {
    let gpu = Vulkan::with_precision(0, false)?;
    if !gpu.device.fused_gelu {
        eprintln!("SKIP gelu128: device unsupported or ANIMA_VK_FUSED_GELU=1 absent");
        return Ok(());
    }
    check_gelu128(&gpu, &[512, 768, 1024, 1536, 2048])
}

#[cfg(test)]
fn check_gelu128(gpu: &Vulkan, rows: &[usize]) -> Result<()> {
    // Read raw words instead of multiplying by an identity: a second GEMM
    // would obscure negative zero and could hide subnormal differences.
    fn words(gpu: &Vulkan, data: &Buf) -> Result<Vec<u16>> {
        gpu.check(data)?;
        let bytes = data.0.len as u64 * 2;
        ensure!(data.0.kind == Kind::Half && data.0.data.size == bytes);
        let transfer = std::rc::Rc::new(
            gpu.device
                .allocate(bytes, gpu_allocator::MemoryLocation::GpuToCpu)?,
        );
        gpu.queue.borrow_mut().copy(
            &data.0.data,
            &transfer,
            0,
            bytes,
            crate::queue::CopyKind::Download,
        )?;
        gpu.sync()?;
        let mapped = transfer
            .alloc
            .as_ref()
            .and_then(|a| a.mapped_slice())
            .context("unmapped FP16 test transfer")?;
        Ok(
            bytemuck::try_cast_slice::<_, u16>(&mapped[..bytes as usize])
                .map_err(|_| anyhow::anyhow!("unaligned FP16 test transfer"))?
                .to_vec(),
        )
    }
    fn signal(i: usize) -> f32 {
        let x = (i as u32).wrapping_mul(0x9e37_79b9);
        let h = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
        (h as i32 >> 16) as f32 / 32768.
    }
    let (n, k) = (8192, 2048);
    let mut weights = (0..n * k)
        .map(|i| f16::from_f32(signal(i + 701) / 8.))
        .collect::<Vec<_>>();
    // Identity, halfway rounding and signed near-zero values, alongside
    // dense products that span every fragment of the reduction.
    weights[..5 * k].fill(f16::ZERO);
    weights[0] = f16::ONE;
    weights[k] = f16::ONE;
    weights[k + 1] = f16::from_f32(1. / 2048.);
    weights[3 * k - 1] = f16::ONE;
    weights[4 * k - 1] = f16::from_f32(0.5);
    weights[5 * k - 1] = f16::NEG_ONE;
    let w = gpu.weight(&weights)?;
    let mut input = (0..rows.iter().copied().max().unwrap() * k)
        .map(signal)
        .collect::<Vec<_>>();
    for (i, row) in input.chunks_exact_mut(k).enumerate() {
        row[0] = [1., -1., 1.418, -1.418, 5.656, -5.656, 0., -0.][i % 8];
        row[1] = 1.;
        row[k - 1] = f16::from_bits(1 + (i % 1024) as u16).to_f32();
    }
    for &m in rows {
        ensure!(expansion_shape(m, n, k, gpu.large_for(m)));
        let x = gpu.upload(&input[..m * k])?;
        let args = [&x, &w];
        let y = gpu.run(Op::Gemm { m, n, k }, &args, m * n)?;
        let separate = gpu.run(Op::HalfGelu, &[&y], m * n)?;
        let fused = gpu.run(Op::GemmGelu { m, n, k }, &args, m * n)?;
        let expected = words(gpu, &separate)?;
        let actual = words(gpu, &fused)?;
        ensure!(actual.len() == m * n && expected.len() == m * n && expected[0] != 0);
        for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a, b, "M={m} at ({}, {}): {a:04x} vs {b:04x}", i / n, i % n);
        }
        eprintln!("gelu128 M={m}: {} FP16 words matched", actual.len());
    }
    Ok(())
}

#[test]
fn large_epilogues_require_square_request_before_dispatch() {
    for (side, batch, m) in [
        (768, 1, 2304),
        (768, 2, 4608),
        (1024, 1, 4096),
        (1024, 2, 8192),
    ] {
        assert_eq!(
            VulkanLargeEpilogues::request_rows(side, side, batch),
            Some(m)
        );
        for (w, h, b) in [
            (side * 2, side / 2, batch),
            (side / 2, side * 2, batch),
            (side, side, 0),
            (side, side, 3),
            (512, 512, batch),
            (832, 1216, batch),
            (1216, 832, batch),
            (usize::MAX, usize::MAX, batch),
        ] {
            assert_eq!(VulkanLargeEpilogues::request_rows(w, h, b), None);
        }
    }
}

#[test]
fn large_epilogues_only_accept_unsplit_dit_shapes() {
    for m in [2304, 4096, 4608, 8192] {
        assert!(!round128_shape(m, 2048, 2048, false));
        assert!(!expansion_shape(m, 8192, 2048, false));
        assert!(round128_shape(m, 2048, 2048, true));
        assert!(expansion_shape(m, 8192, 2048, true));
        assert!(!round128_shape(m, 8192, 2048, true));
        assert!(!expansion_shape(m, 2048, 2048, true));
        for n in [2048, 8192] {
            assert!(gemm128_shape(m, n, 2048));
            assert_eq!(
                projection_slice(
                    [m, n, 2048],
                    n == 2048,
                    false,
                    true,
                    LegacyAlignment::default()
                ),
                2048
            );
        }
    }
    for m in [687, 781, 2303, 2305, 3952, 7904, 8064, 8193] {
        assert!(!round128_shape(m, 2048, 2048, true));
        assert!(!expansion_shape(m, 8192, 2048, true));
    }
}

#[test]
#[ignore = "requires RTX 4080 SUPER, ANIMA_VK_LARGE_EPILOGUES=1 and both fused paths enabled"]
fn large_epilogues_match_separate_bits() -> Result<()> {
    let gpu = Vulkan::with_precision(0, false)?;
    ensure!(
        gpu.device.large_epilogues && gpu.device.fused_gelu && gpu.device.round_gemm,
        "large epilogues not enabled on {}",
        gpu.device.name
    );
    for (index, (side, batch)) in [(768, 1), (1024, 1), (768, 2), (1024, 2)]
        .into_iter()
        .enumerate()
    {
        let m = VulkanLargeEpilogues::ROWS[index];
        ensure!(!gpu.large_for(m));
        gpu.begin_mixed_dit(side / 2, side * 2, batch);
        ensure!(!gpu.large_for(m));
        gpu.begin_mixed_dit(side, side, batch);
        ensure!(gpu.large_for(m) && !gpu.large_for(m * 2));
        check_round128(&gpu, m)?;
        check_gelu128(&gpu, &[m])?;
        let actual = gpu.take_vulkan_large_epilogues().unwrap();
        let mut expected = [0; 4];
        expected[index] = 1;
        assert_eq!(actual.round128, expected);
        assert_eq!(actual.gelu128, expected);
        ensure!(!gpu.large_for(m));
    }
    let next = gpu.take_vulkan_large_epilogues().unwrap();
    assert_eq!(next.round128, [0; 4]);
    assert_eq!(next.gelu128, [0; 4]);
    Ok(())
}

#[test]
fn gemm128_requires_complete_large_tiles() {
    assert!(gemm128_shape(512, 640, 96));
    assert!(gemm128_shape(2048, 8192, 2048));
    assert!(gemm128_shape(2048, 2048, 8192));
    for (m, n, k) in [
        (384, 512, 32),
        (512, 384, 32),
        (512, 576, 32),
        (513, 512, 32),
        (512, 512, 68),
        (512, 512, 0),
    ] {
        assert!(!gemm128_shape(m, n, k));
    }
}

#[test]
#[ignore = "requires Vulkan, large tiles on compatible NVIDIA GPUs"]
fn full_tiles_match_cpu_for_float_and_packed_inputs() -> Result<()> {
    let gpu = Vulkan::with_precision(0, false)?;
    eprintln!("128x128 enabled: {}", gpu.device.gemm128);
    let (m, n, k) = (512, 640, 96);
    // Three nonzero terms span all K blocks. Integers and powers of
    // two keep every product and sum exactly representable in FP32.
    let x = (0..m * k)
        .map(|i| ((i * 43 + i / k * 17) % 2017) as f32 - 1008.)
        .collect::<Vec<_>>();
    let mut weights = vec![f16::ZERO; n * k];
    for (col, row) in weights.chunks_exact_mut(k).enumerate() {
        row[0] = f16::ONE;
        row[1 + col % (k - 2)] = f16::from_f32(-0.5);
        row[k - 1] = f16::from_f32(2.);
    }
    let w = gpu.weight(&weights)?;
    let packed = x.iter().copied().map(f16::from_f32).collect::<Vec<_>>();
    for (op, input) in [
        (Op::Gemm { m, n, k }, gpu.upload(&x)?),
        (Op::HalfGemm { m, n, k }, gpu.weight(&packed)?),
    ] {
        let y = gpu.run(op, &[&input, &w], m * n)?;
        for (i, actual) in gpu.read(&y, m * n)?.into_iter().enumerate() {
            let start = i / n * k;
            let expected = x[start] - 0.5 * x[start + 1 + i % n % (k - 2)] + 2. * x[start + k - 1];
            assert_eq!(expected, actual, "{op:?} output {i}");
        }
    }
    Ok(())
}

// Every score is the same negative number. Each value channel has a
// single nonzero key, so its causal result is either exactly zero or
// the KV head's power of two divided by the visible prefix length.
#[test]
#[ignore = "requires real Vulkan device"]
fn text_sdpa_causal_gqa() -> Result<()> {
    let gpu = Vulkan::with_precision(0, false)?;
    eprintln!("compensated text SDPA enabled: {}", gpu.device.text_sdpa);
    let (heads, kv, dim) = (16usize, 8usize, 128usize);
    for q in [63usize, 64, 129, 512, 687] {
        let len = q * heads * dim;
        let mut queries = vec![0.; len];
        queries.iter_mut().step_by(dim).for_each(|x| *x = 16.);
        let mut keys = vec![0.; q * kv * dim];
        keys.iter_mut().step_by(dim).for_each(|x| *x = -128.);
        let mut values = vec![0.; keys.len()];
        let location = |d: usize| {
            let boundaries = [
                0,
                1,
                15,
                16,
                31,
                32,
                63,
                64,
                127,
                128,
                511,
                512,
                q - 2,
                q - 1,
            ];
            boundaries.get(d).copied().unwrap_or(d * 37) % q
        };
        for d in 0..dim {
            for group in 0..kv {
                values[(location(d) * kv + group) * dim + d] = (1u32 << group) as f32;
            }
        }
        let (a, b, c) = (
            gpu.upload(&queries)?,
            gpu.upload(&keys)?,
            gpu.upload(&values)?,
        );
        let args = [&a, &b, &c];
        let op = Op::TextAttention {
            q,
            k: q,
            heads,
            kv,
            dim,
            causal: true,
        };
        let y = gpu.run(op, &args, len)?;
        let got = gpu.read(&y, len)?;
        if q < 64 || !gpu.device.text_sdpa {
            let baseline = gpu.run(
                Op::Attention {
                    q,
                    k: q,
                    heads,
                    kv,
                    dim,
                    causal: true,
                },
                &args,
                len,
            )?;
            for (i, want) in gpu.read(&baseline, len)?.into_iter().enumerate() {
                assert_eq!(got[i].to_bits(), want.to_bits(), "fallback q={q}, i={i}");
            }
            continue;
        }
        for (i, &actual) in got.iter().enumerate() {
            let row = i / (heads * dim);
            let group = (i / dim % heads) / (heads / kv);
            let expected = if location(i % dim) <= row {
                (1u32 << group) as f32 / (row + 1) as f32
            } else {
                0.
            };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "q={q}, i={i}, got {actual} vs {expected}"
            );
        }
    }
    Ok(())
}

// K intervals measured by tools/check_text_splits.py. The precision
// path reproduces the reference reduction order for text projections.
// Each chunk must cover complete 32-wide cooperative matrix tiles.
fn text_chunk(m: usize, n: usize, k: usize) -> usize {
    match (n, k, m) {
        (1024, 1024, 609..=640) => 512,
        (1024, 2048, 17..=32 | 97..=128 | 193..=320 | 609..=640) => 1024,
        (1024, 2048, 641..=768) => 704,
        (1024, 3072, 2..=6) => 384,
        (1024, 3072, 65..=128 | 193..=254) => 640,
        (1024, 3072, 129..=160 | 299..=314 | 321..=384 | 641..=832) => 1024,
        (1024, 3072, 17..=32 | 255..=298 | 315..=320 | 449..=573 | 577..=640) => 1536,
        (1024, 4096, 2..=16) => 256,
        (1024, 4096, 17..=35 | 64 | 318..=320 | 481..=608) => 2048,
        (1024, 4096, 51..=63 | 65..=128 | 180..=191 | 193..=256 | 385..=480) => 832,
        (1024, 4096, 129..=160 | 192 | 257..=317 | 321..=384 | 641..=832) => 1408,
        (1024, 4096, 161..=179) => 704,
        (1024, 4096, 609..=640) => 1024,
        (3072, 1024, 769..=896 | 903..=1024) | (4096, 1024, 703..=768) => 512,
        _ => k,
    }
}

// Preserve the original mixed and Precise schedules. A legacy experiment
// changes only dense Gemm and can align text and DiT independently.
fn projection_slice(
    [m, n, k]: [usize; 3],
    mixed: bool,
    aligned: bool,
    sdpa64: bool,
    legacy: LegacyAlignment,
) -> usize {
    let dit = aligned || legacy.dit_gemm;
    match (m, n, k) {
        (_, 1024 | 3072 | 4096, _) if aligned || legacy.text_gemm => text_chunk(m, n, k),
        (17..=32, 1024, 2048 | 3072) => k / 2,
        (2..=6, 1024, 3072) => 384,
        (2..=16, 1024, 4096) if sdpa64 => 256,
        (17..=35 | 64, 1024, 4096) if sdpa64 => 2048,
        (51..=63, 1024, 4096) if sdpa64 => 832,
        (384 | 768, 64, 2048) if mixed || dit => 704,
        (384 | 768, 2048, 2048) if dit => 704,
        (384, 8192, 2048) if dit => 1024,
        (384, 2048, 8192) if dit => 832,
        (256 | 512, 2048, 8192) if dit => 1664,
        (256 | 512, 64, 2048) if mixed || dit => 448,
        (768 | 1024 | 1536 | 2048 | 4096, 2048, 8192) if dit => 2752,
        _ => k,
    }
}

#[test]
fn legacy_long_prompt_projection_routes() -> Result<()> {
    let off = LegacyAlignment::default();
    let text = "text-gemm".parse()?;
    let dit = "dit".parse()?;
    for (shape, split, stage) in [
        ([687, 1024, 2048], 704, text),
        ([687, 1024, 3072], 1024, text),
        ([781, 1024, 4096], 1408, text),
        ([768, 2048, 2048], 704, dit),
        ([768, 2048, 8192], 2752, dit),
        ([768, 64, 2048], 704, dit),
    ] {
        let other = if stage == text { dit } else { text };
        for plan in [off, other] {
            assert_eq!(projection_slice(shape, false, false, true, plan), shape[2]);
        }
        assert_eq!(projection_slice(shape, false, true, true, off), split);
        assert_eq!(projection_slice(shape, false, false, true, stage), split);
    }
    assert_eq!(
        projection_slice([768, 64, 2048], true, false, true, off),
        704
    );
    Ok(())
}

#[test]
fn text_intervals_match_reference_scan() {
    let mut checked = 0;
    for row in include_str!("../../../docs/solver-matrix/text-splits.csv")
        .lines()
        .skip(1)
    {
        let numbers = row
            .split(',')
            .map(|s| s.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        let [n, k, first, last, expected, different]: [usize; 6] = numbers.try_into().unwrap();
        assert_eq!(different, 0);
        assert!(expected <= k && expected.is_multiple_of(32));
        for m in first..=last {
            assert_eq!(text_chunk(m, n, k), expected, "m={m} n={n} k={k}");
            checked += 1;
        }
    }
    assert_eq!(checked, 8 * 1023);
}

impl Vulkan {
    fn large_for(&self, m: usize) -> bool {
        self.device.large_epilogues && self.large_rows.get() == Some(m)
    }

    // Each fast path calls this only after the queue accepted its dispatch.
    // No device synchronization, profiler or process-wide counters needed.
    fn record_large_dispatch(&self, m: usize, n: usize) {
        if self.large_for(m)
            && let Some(i) = VulkanLargeEpilogues::ROWS.iter().position(|&r| r == m)
        {
            let mut counters = self.large_dispatches.get();
            let count = match n {
                2048 => &mut counters.round128[i],
                8192 => &mut counters.gelu128[i],
                _ => return,
            };
            *count = count.saturating_add(1);
            self.large_dispatches.set(counters);
        }
    }
}

impl Backend for Vulkan {
    type Buf = Buf;

    fn begin_mixed_dit(&self, width: usize, height: usize, batch: usize) {
        self.large_dispatches.set(Default::default());
        self.large_rows
            .set(VulkanLargeEpilogues::request_rows(width, height, batch));
    }

    fn take_vulkan_large_epilogues(&self) -> Option<VulkanLargeEpilogues> {
        self.large_rows.set(None);
        self.device
            .large_epilogues
            .then(|| self.large_dispatches.take())
    }

    fn profile_label(&self, stage: &'static str) {
        if let Some(p) = &self.device.profile {
            p.label(stage);
        }
    }

    fn capabilities(&self) -> anima_tensor::Capabilities {
        let coop = self.cooperative_matrix();
        let compensated = self.compensated_attention(128);
        anima_tensor::Capabilities {
            half_attention: self.device.shuffle
                && self.device.limits.max_compute_shared_memory_size >= 24576,
            packed_gemm: true,
            compensated,
            native_bf16: false,
            compact_text_bf16: false,
            dense_text: if self.device.text_sdpa {
                "FP32 GEMV / segmented FP32 GEMM, compensated causal GQA at >=131072 query elements (D=128)"
            } else if self.device.shuffle {
                "FP32 GEMV / segmented FP32 GEMM"
            } else {
                "FP32 GEMM"
            },
            packed_mlp: if self.device.fused_gelu && self.device.large_epilogues {
                "cooperative 128x128, fused GELU for dense [512|768|1024|1536|2048|2304|4096|4608|8192,8192,2048], FP32 accumulation and FP16 stores"
            } else if self.device.fused_gelu {
                "cooperative 128x128, fused GELU for dense [512|768|1024|1536|2048,8192,2048], FP32 accumulation and FP16 stores"
            } else if self.device.gemm128 {
                "packed cooperative 128x128 where aligned"
            } else if coop {
                "packed cooperative 64x64 where aligned"
            } else {
                "packed FP16, FP32 accumulation"
            },
            gemm: if self.device.round_gemm && self.device.large_epilogues {
                if self.device.mod2 {
                    "FP16 cooperative 128x128 on aligned dense GEMM / mod2 for mixed [2,256,2048] and [2,6144,256] / round128 for dense [2048|2304|4096|4608|8192,2048,2048] / FP32 accumulation"
                } else {
                    "FP16 cooperative 128x128 on aligned dense GEMM / round128 for dense [2048|2304|4096|4608|8192,2048,2048] / FP32 accumulation"
                }
            } else if self.device.round_gemm && self.device.mod2 {
                "FP16 cooperative 128x128 on aligned dense GEMM / mod2 for mixed [2,256,2048] and [2,6144,256] / round128 for dense 2048^3 / FP32 accumulation"
            } else if self.device.round_gemm {
                "FP16 cooperative 128x128 on aligned dense GEMM / round128 for dense 2048^3 / FP32 accumulation"
            } else if self.device.mod2 {
                "FP16 cooperative 128x128 on aligned dense GEMM / mod2 for mixed [2,256,2048] and [2,6144,256] / FP32 accumulation"
            } else if self.device.gemm128 {
                "FP16 cooperative 128x128 on aligned dense GEMM / FP32 accumulation"
            } else if coop {
                "FP16 cooperative 16x16x16 / generic FP32 accumulation"
            } else {
                "portable packed FP16 / FP32 accumulation"
            },
            attention: if compensated {
                "compensated cooperative"
            } else if let Some(label) = self.legacy.attention_label() {
                label
            } else if coop {
                "FP32 tiled / online"
            } else {
                "FP32 online"
            },
            mixed_attention: if self.device.stream_attention {
                "FP16 cooperative with tiled KV where aligned, online FP32 softmax"
            } else {
                "FP16 cooperative 16x16x16, online FP32 softmax"
            },
        }
    }
    fn device_name(&self) -> String {
        self.device.name.clone()
    }
    fn upload(&self, data: &[f32]) -> Result<Buf> {
        self.stage(bytemuck::cast_slice(data), data.len(), Kind::Float)
    }

    fn dpm_coefficients(&self, sigmas: &[f32]) -> Result<Option<Vec<[f32; 3]>>> {
        ensure!(
            (2..=1 << 24).contains(&sigmas.len())
                && sigmas
                    .windows(2)
                    .all(|w| w[0].is_finite() && w[0] > w[1] && w[1] > 0.),
            "invalid DPM++ sigma grid"
        );
        if !self.device.shuffle {
            return Ok(None);
        }
        let n = sigmas.len() - 1;
        let src = self.upload(sigmas)?;
        let out = self.pool.get(&self.device, n * 3, Kind::Float)?;
        self.queue.borrow_mut().dispatch(
            "dpm",
            include_bytes!(concat!(env!("OUT_DIR"), "/dpm.spv")),
            &[&out.0.data, &src.0.data],
            &[n as u32, 0, 0, 0, 0, 0, 0, 0],
            grid(n.div_ceil(128)),
            None,
        )?;
        Ok(Some(
            self.read(&out, n * 3)?
                .as_chunks::<3>()
                .0
                .iter()
                .map(|r| [r[0], r[1], r[2]])
                .collect(),
        ))
    }

    fn spatial_angles(&self, phases: &[f32]) -> Result<Buf> {
        if !self.device.shuffle || !phases.iter().all(|x| x.abs() <= 65536.0) {
            return self.upload(&anima_tensor::spatial_table(phases)?);
        }
        ensure!(
            !phases.is_empty()
                && phases.len().is_multiple_of(64)
                && phases.len() <= i32::MAX as usize / 2,
            "invalid phase table"
        );
        let count = 2 * phases.len();
        let src = self.upload(phases)?;
        let table = self.pool.get(&self.device, count, Kind::Float)?;
        self.queue.borrow_mut().dispatch(
            "text_rope",
            include_bytes!(concat!(env!("OUT_DIR"), "/text_rope.spv")),
            &[&table.0.data, &src.0.data],
            &[count as u32, 128, 0, 0, 2, 0, 0, 0],
            grid(phases.len().div_ceil(128)),
            None,
        )?;
        Ok(table)
    }

    fn time_features(&self, t: f32) -> Result<Buf> {
        ensure!(t.is_finite(), "invalid time");
        if !self.device.shuffle || t.abs() > 65536.0 {
            let mut data = vec![0.; 2048];
            for i in 0..1024 {
                let angle = t * (-10000f32.ln() * i as f32 / 1024.).exp();
                (data[i + 1024], data[i]) = angle.sin_cos();
            }
            return self.upload(&data);
        }
        let table = self.pool.get(&self.device, 2048, Kind::Float)?;
        self.queue.borrow_mut().dispatch(
            "text_rope",
            include_bytes!(concat!(env!("OUT_DIR"), "/text_rope.spv")),
            &[&table.0.data],
            &[2048, 2048, t.to_bits(), 0, 3, 0, 0, 0],
            [8, 1, 1],
            None,
        )?;
        Ok(table)
    }

    fn text_rope(&self, length: usize, dim: usize, theta: f32) -> Result<Buf> {
        let count = anima_tensor::rotary_size(length, dim, theta)?;
        let table = self.pool.get(&self.device, count, Kind::Float)?;
        if self.device.shuffle && theta <= 1e8 && length <= 65536 {
            // A split scalar log keeps the fractional bits when the exponent
            // is reduced on device. Tensor data never leaves the GPU.
            let log = f64::from(theta).log2();
            let hi = log as f32;
            let lo = (log - f64::from(hi)) as f32;
            // The adapter constructs its tiny inverse-frequency table on
            // the host. Qwen computes frequencies on the device instead.
            let adapter = dim == 64 && theta == 10000.;
            let frequencies;
            let mut buffers = vec![&table.0.data];
            if adapter {
                let inv: Vec<_> = (0..dim / 2)
                    .map(|i| 1.0 / f64::from(theta).powf((2 * i) as f64 / dim as f64) as f32)
                    .collect();
                frequencies = self.upload(&inv)?;
                buffers.push(&frequencies.0.data);
            }
            self.queue.borrow_mut().dispatch(
                "text_rope",
                include_bytes!(concat!(env!("OUT_DIR"), "/text_rope.spv")),
                &buffers,
                &[
                    count as u32,
                    dim as u32,
                    hi.to_bits(),
                    lo.to_bits(),
                    u32::from(adapter),
                    0,
                    0,
                    0,
                ],
                grid((count / 2).div_ceil(128)),
                None,
            )?;
            return Ok(table);
        }
        drop(table);
        let mut data = vec![0.; count];
        for (pos, row) in data.chunks_exact_mut(dim).enumerate() {
            for i in 0..dim / 2 {
                let phase = pos as f32 * (1. / theta.powf((2 * i) as f32 / dim as f32));
                (row[i + dim / 2], row[i]) = phase.sin_cos();
            }
        }
        self.upload(&data)
    }

    fn weight(&self, data: &[f16]) -> Result<Buf> {
        self.stage(bytemuck::cast_slice(data), data.len(), Kind::Half)
    }

    fn read(&self, buf: &Buf, len: usize) -> Result<Vec<f32>> {
        self.download(buf, len)
    }

    fn concat(&self, chunks: &[(&Buf, usize)]) -> Result<Buf> {
        let mut total = 0usize;
        for &(buf, len) in chunks {
            self.check(buf)?;
            ensure!(
                buf.0.kind == Kind::Float && len > 0 && len <= buf.0.len,
                "invalid Vulkan concatenation range or type"
            );
            total = total
                .checked_add(len)
                .context("concatenation size overflow")?;
        }
        let out = self.pool.get(&self.device, total, Kind::Float)?;
        let mut offset = 0;
        let mut queue = self.queue.borrow_mut();
        for &(buf, len) in chunks {
            let bytes = len as u64 * 4;
            queue.copy(
                &buf.0.data,
                &out.0.data,
                offset,
                bytes,
                crate::queue::CopyKind::Concat,
            )?;
            offset += bytes;
        }
        Ok(out)
    }

    fn sync(&self) -> Result<()> {
        self.queue.borrow_mut().flush()
    }

    fn trim(&self) -> Result<()> {
        self.sync()?;
        self.pool.trim();
        Ok(())
    }

    fn memory(&self) -> (u64, u64) {
        (self.device.current.get(), self.device.peak.get())
    }

    fn available_bytes(&self) -> Option<u64> {
        self.device.available()
    }

    fn try_rounded_gemm(&self, x: &Buf, w: &Buf, [m, n, k]: [usize; 3]) -> Result<Option<Buf>> {
        // These shapes always select the unsplit cooperative128 path when
        // gemm128 is enabled. Never replace the aligned Precise reductions.
        if !self.device.round_gemm || !round128_shape(m, n, k, self.large_for(m)) {
            return Ok(None);
        }
        self.check(x)?;
        self.check(w)?;
        let op = Op::MixedGemm { m, n, k };
        let len = m.checked_mul(n).context("rounded GEMM output overflow")?;
        op.validate(
            &[
                (x.0.len, x.0.kind == Kind::Half),
                (w.0.len, w.0.kind == Kind::Half),
            ],
            len,
        )?;
        let out = self.pool.get(&self.device, len, Kind::Float)?;
        self.queue.borrow_mut().dispatch(
            "round128",
            include_bytes!(concat!(env!("OUT_DIR"), "/round128.spv")),
            &[&out.0.data, &x.0.data, &w.0.data],
            &[m as u32, n as u32, k as u32, 0, 0, 0, 0, 0],
            [(n / 128) as u32, (m / 128) as u32, 1],
            Some(op),
        )?;
        self.record_large_dispatch(m, n);
        Ok(Some(out))
    }

    fn run(&self, op: Op, args: &[&Buf], len: usize) -> Result<Buf> {
        use Op::*;
        let mut inputs = Vec::with_capacity(args.len());
        for buf in args {
            self.check(buf)?;
            inputs.push((buf.0.len, buf.0.kind == Kind::Half));
        }
        op.validate(&inputs, len)?;
        if let MixedGemm { m, n, k } = op
            && self.device.mod2
            && mod2_shape(m, n, k)
        {
            // These two unsplit shapes have exactly two logical rows and
            // N/16 complete tiles. A subgroup stores one 16x16 fragment,
            // including 14 unused rows kept outside the logical result.
            let out = self
                .pool
                .get_padded(&self.device, len, Kind::Float, 16 * n)?;
            self.queue.borrow_mut().dispatch(
                "mod2",
                include_bytes!(concat!(env!("OUT_DIR"), "/mod2.spv")),
                &[&out.0.data, &args[0].0.data, &args[1].0.data],
                &[n as u32, k as u32, 0, 0, 0, 0, 0, 0],
                [(n / 16) as u32, 1, 1],
                Some(op),
            )?;
            return Ok(out);
        }
        // The mixed output projection has its own split-K schedule. Keep it
        // independent from precise QKV and from quantized weights.
        let mixed_dense = matches!(op, MixedGemm { .. });
        let op = match op {
            MixedGemm { m, n, k } => Gemm { m, n, k },
            other => other,
        };
        if let GemmGelu { m, n, k } = op {
            if self.device.fused_gelu && expansion_shape(m, n, k, self.large_for(m)) {
                let out = self.pool.get(&self.device, len, Kind::Half)?;
                self.queue.borrow_mut().dispatch(
                    "gelu128",
                    include_bytes!(concat!(env!("OUT_DIR"), "/gelu128.spv")),
                    &[&out.0.data, &args[0].0.data, &args[1].0.data],
                    &[m as u32, n as u32, k as u32, 0, 0, 0, 0, 0],
                    [(n / 128) as u32, (m / 128) as u32, 1],
                    Some(op),
                )?;
                self.record_large_dispatch(m, n);
                return Ok(out);
            }
            // Preserve the cooperative/SIMT dispatch and the explicit FP16
            // rounding point in the existing packed GELU shader.
            let y = self.run(Gemm { m, n, k }, args, len)?;
            return self.run(HalfGelu, &[&y], len);
        }
        if let RmsRope { heads, dim } | HalfRmsRope { heads, dim } = op
            && !self.device.shuffle
        {
            let norm = self.run(
                Rms {
                    width: dim,
                    eps: 1e-6,
                },
                &args[..2],
                len,
            )?;
            let norm = if matches!(op, HalfRmsRope { .. }) {
                self.run(RoundF16, &[&norm], len)?
            } else {
                norm
            };
            return self.run(Rope { heads, dim }, &[&norm, args[2]], len);
        }
        // Short prompts often have an incomplete M tile. Reserve physical
        // rows for unconditional cooperative stores, with bounded overhead.
        let matrix_capacity = match op {
            // A 512-key attention dispatch may append 15 per-head flags
            // outside the logical output. If padding exceeds the descriptor
            // limit, use the dense shader without reading that metadata.
            HalfAttention {
                batch,
                heads,
                k: 512,
                ..
            } => batch
                .checked_mul(heads)
                .and_then(|v| v.checked_mul(15))
                .and_then(|v| len.checked_add(v))
                .filter(|&capacity| {
                    capacity <= self.device.limits.max_storage_buffer_range as usize / 4
                }),
            Gemm { m, n, k } | HalfGemm { m, n, k }
                if self.cooperative_matrix()
                    && m > 1
                    && (n.is_multiple_of(64)
                        || matches!(
                            op,
                            HalfGemm {
                                n: 96,
                                k: 864 | 1728,
                                ..
                            }
                        ))
                    && (k.is_multiple_of(32) || k == 68 && matches!(op, Gemm { .. }))
                    && (m.is_multiple_of(64) || n <= 8192) =>
            {
                m.next_multiple_of(64).checked_mul(n).filter(|&capacity| {
                    capacity <= self.device.limits.max_storage_buffer_range as usize / 4
                })
            }
            _ => None,
        };
        let out = self.pool.get_padded(
            &self.device,
            len,
            if matches!(op, HalfIm2Col { .. } | HalfGelu) {
                Kind::Half
            } else {
                Kind::Float
            },
            matrix_capacity.unwrap_or(len),
        )?;
        let mut buffers = vec![&out.0.data];
        buffers.extend(args.iter().map(|b| &b.0.data));
        macro_rules! launch {
            ($name:literal, $push:expr, $grid:expr) => {
                self.queue.borrow_mut().dispatch(
                    $name,
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")),
                    &buffers,
                    &$push,
                    $grid,
                    Some(op),
                )?
            };
        }
        match op {
            TextGemm { m, n, k } | TextBiasGemm { m, n, k } => {
                // Only mixed dense text uses these two operations. Keep
                // Precise's half-input GEMM partitioning independent.
                let bias = matches!(op, TextBiasGemm { .. });
                if self.device.shuffle
                    && let Some(lanes) = crate::text_reduction::small_lanes(m, n, k, bias)
                {
                    launch!(
                        "text_gemv",
                        [
                            m as u32,
                            n as u32,
                            k as u32,
                            u32::from(bias),
                            lanes as u32,
                            0,
                            0,
                            0
                        ],
                        [n.div_ceil(128 / lanes) as u32, m as u32, 1]
                    );
                    return Ok(out);
                }
                let (chunk, sliced, bias_first) =
                    crate::text_reduction::plan(m, n, k, bias, self.device.shuffle);
                launch!(
                    "text_gemm",
                    [
                        m as u32,
                        n as u32,
                        k as u32,
                        u32::from(bias),
                        chunk as u32,
                        u32::from(sliced),
                        u32::from(bias_first),
                        0
                    ],
                    [n.div_ceil(64) as u32, m.div_ceil(16) as u32, 1]
                );
            }
            HalfGelu | HalfIm2Col { .. } => {
                let mut params = [len as u32 / 2, 4, 0, 0, 0, 0, 0, 0];
                if let HalfIm2Col {
                    h,
                    w,
                    c,
                    factor,
                    offset,
                } = op
                {
                    params = [
                        len as u32 / 2,
                        6,
                        h as u32,
                        w as u32,
                        c as u32,
                        factor as u32,
                        offset as u32,
                        0,
                    ];
                }
                launch!("packed_point", params, grid((len / 2).div_ceil(256)));
            }
            HalfGemm { m, n, k } => {
                let params = [m as u32, n as u32, k as u32, 0, k as u32, 0, 0, 0];
                let tiles = [n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1];
                if self.device.gemm128 && matrix_capacity.is_some() && gemm128_shape(m, n, k) {
                    launch!(
                        "packed_cooperative128",
                        params,
                        [(n / 128) as u32, (m / 128) as u32, 1]
                    );
                } else if matrix_capacity.is_some() && n == 96 {
                    launch!("packed_vae96", params, [1, tiles[1], 1]);
                } else if matrix_capacity.is_some() {
                    launch!("packed_cooperative", params, tiles);
                } else {
                    launch!("packed_gemm", params, tiles);
                }
            }
            HalfAttention {
                batch,
                q,
                k,
                heads,
                dim,
            } => {
                ensure!(
                    self.capabilities().half_attention,
                    "mixed attention requires FP16 cooperative matrices and 24 KiB shared memory"
                );
                let mut params = [q as u32, k as u32, heads as u32, 0, 0, 0, 0, 0];
                let mut groups = grid(q.div_ceil(16) * heads);
                groups[2] = batch as u32;
                if self.device.stream_attention && k.is_multiple_of(64) && q >= 16 {
                    // Inputs have been validated as FP32 [batch,k,heads,dim].
                    // Two packed copies together use one input's byte count.
                    // The optional flags reserve one uvec2 per 32-key group.
                    let elements = batch * k * heads * dim;
                    let flags = if k == 512 { elements / 4 } else { 0 };
                    let capacity = if flags != 0 {
                        elements
                            .checked_add(batch * heads * 64)
                            .context("packed attention flags overflow")?
                    } else {
                        elements
                    };
                    let kp = self
                        .pool
                        .get_padded(&self.device, elements, Kind::Half, capacity)?;
                    let vp = self.pool.get(&self.device, elements, Kind::Half)?;

                    params[3] = dim as u32;
                    params[4] = flags as u32;
                    let mut pack_grid = grid(k / 32 * heads);
                    pack_grid[2] = batch as u32;
                    self.queue.borrow_mut().dispatch(
                        "kv_pack",
                        include_bytes!(concat!(env!("OUT_DIR"), "/kv_pack.spv")),
                        &[&kp.0.data, &vp.0.data, &args[1].0.data, &args[2].0.data],
                        &params,
                        pack_grid,
                        Some(op),
                    )?;
                    // Both outputs are retained by the command queue. Its
                    // inter-dispatch barrier makes packed writes visible.
                    let packed = [&out.0.data, &args[0].0.data, &kp.0.data, &vp.0.data];
                    let (name, code): (_, &'static [u8]) = if dim == 128 {
                        (
                            "stream128",
                            include_bytes!(concat!(env!("OUT_DIR"), "/stream128.spv")),
                        )
                    } else {
                        (
                            "stream64",
                            include_bytes!(concat!(env!("OUT_DIR"), "/stream64.spv")),
                        )
                    };
                    self.queue.borrow_mut().dispatch(
                        name,
                        code,
                        &packed,
                        &params,
                        groups,
                        Some(op),
                    )?;
                    return Ok(out);
                }
                if matrix_capacity.is_some() {
                    // The existing inter-dispatch barrier orders writes to
                    // the 15 flags per batch/head before the attention read.
                    params[3] = len as u32;
                    params[4] = 1;
                    let mut scans = grid(heads * 15);
                    scans[2] = batch as u32;
                    if dim == 128 {
                        launch!("mixed128", params, scans);
                    } else {
                        launch!("mixed64", params, scans);
                    }
                    params[4] = 0;
                }
                if dim == 128 {
                    launch!("mixed128", params, groups);
                } else {
                    launch!("mixed64", params, groups);
                }
            }
            Gemm { m: 1, n, k }
                if self.device.shuffle
                    && matches!((n, k), (2048 | 6144 | 256, 2048) | (4096 | 6144, 256)) =>
            {
                let lanes = if k == 256 {
                    8
                } else if n == 256 {
                    32
                } else {
                    16
                };
                launch!(
                    "gemv",
                    [n as u32, k as u32, lanes as u32, 0, 0, 0, 0, 0],
                    grid((n * lanes).div_ceil(128))
                );
            }
            RmsRope { heads, dim } | HalfRmsRope { heads, dim } => {
                let rows = len / dim;
                launch!(
                    "rms_rope",
                    [
                        rows as u32,
                        heads as u32,
                        u32::from(matches!(op, HalfRmsRope { .. })),
                        0,
                        0,
                        0,
                        0,
                        0
                    ],
                    grid(rows.div_ceil(4))
                );
            }
            Gemm { m, n, k }
            | Int8 { m, n, k, .. }
            | Fp8 { m, n, k, .. }
            | Ggml { m, n, k, .. } => {
                let rotated;
                if matches!(op, Int8 { group: 256, .. }) {
                    rotated = self.pool.get(&self.device, m * k, Kind::Float)?;
                    let groups = m * k / 256;
                    self.queue.borrow_mut().dispatch(
                        "convrot",
                        include_bytes!(concat!(env!("OUT_DIR"), "/convrot.spv")),
                        &[&rotated.0.data, &args[0].0.data],
                        &[groups as u32, 0, 0, 0, 0, 0, 0, 0],
                        grid(groups),
                        Some(op),
                    )?;
                    buffers[1] = &rotated.0.data;
                }
                let format_id = match op {
                    Ggml { ty, .. } => ty,
                    Int8 { .. } => 1,
                    Fp8 { e5m2, .. } => 256 + u32::from(e5m2),
                    _ => 0,
                };
                let slice = projection_slice(
                    [m, n, k],
                    mixed_dense,
                    self.device.aligned,
                    self.device.sdpa64,
                    if matches!(op, Gemm { .. }) && !mixed_dense {
                        self.legacy
                    } else {
                        LegacyAlignment::default()
                    },
                );
                let params = [
                    m as u32,
                    n as u32,
                    k as u32,
                    format_id,
                    slice as u32,
                    0,
                    0,
                    0,
                ];
                let tiles = [n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1];
                if let Some(stride) = matrix_capacity
                    && slice < k
                {
                    // Store contiguous K partials, then perform one FP32
                    // reduction over each output in ascending split order.
                    let parts = k.div_ceil(slice);
                    let partial = self.pool.get(&self.device, parts * stride, Kind::Float)?;
                    let mut queue = self.queue.borrow_mut();
                    queue.dispatch(
                        "cooperative",
                        include_bytes!(concat!(env!("OUT_DIR"), "/cooperative.spv")),
                        &[&partial.0.data, &args[0].0.data, &args[1].0.data],
                        &params,
                        [tiles[0], tiles[1], parts as u32],
                        Some(op),
                    )?;
                    queue.dispatch(
                        "point",
                        include_bytes!(concat!(env!("OUT_DIR"), "/point.spv")),
                        &[&out.0.data, &partial.0.data],
                        &[len as u32, 8, stride as u32, parts as u32, 0, 0, 0, 0],
                        grid(len.div_ceil(256)),
                        Some(op),
                    )?;
                } else if matrix_capacity.is_some() && k == 68 {
                    launch!("patch68", params, tiles);
                } else if self.device.gemm128
                    && matrix_capacity.is_some()
                    && slice == k
                    && matches!(op, Gemm { .. })
                    && gemm128_shape(m, n, k)
                {
                    launch!(
                        "cooperative128",
                        params,
                        [(n / 128) as u32, (m / 128) as u32, 1]
                    );
                } else if matrix_capacity.is_some() {
                    launch!("cooperative", params, tiles);
                } else {
                    launch!("gemm", params, tiles);
                }
            }
            Rms { width, .. } | Ada { width } | HalfAda { width, .. } => {
                let (ada, eps) = if let Rms { eps, .. } = op {
                    (0, eps)
                } else if let HalfAda { final_layer, .. } = op {
                    (2 + u32::from(final_layer), 1e-6)
                } else {
                    (1, 1e-6)
                };
                let rows = len / width;
                let params = [rows as u32, width as u32, ada, eps.to_bits(), 0, 0, 0, 0];
                // Welford merges require equal-sized partials for AdaLN.
                // RMSNorm is just a sum of squares, so vector tails may be empty.
                if self.device.shuffle && width.is_multiple_of(if ada == 0 { 4 } else { 512 }) {
                    let groups = if width <= 128 { rows.div_ceil(4) } else { rows };
                    launch!("norm_vector", params, grid(groups));
                } else {
                    launch!("norm", params, grid(rows));
                }
            }
            TextAttention {
                q,
                k,
                heads,
                kv,
                dim,
                causal,
            }
            | Attention {
                q,
                k,
                heads,
                kv,
                dim,
                causal,
            } => {
                ensure!(
                    dim <= 384,
                    "Vulkan attention supports head dimensions up to 384"
                );
                let rows = q * heads;
                let params = [
                    rows as u32,
                    k as u32,
                    heads as u32,
                    kv as u32,
                    dim as u32,
                    causal as u32,
                    0,
                    0,
                ];
                let subgroups = grid(rows.div_ceil(4));
                let legacy = if matches!(op, Attention { .. }) {
                    self.legacy
                } else {
                    LegacyAlignment::default()
                };
                match (self.device.subgroup32, dim) {
                    (true, 128)
                        if self.device.text_sdpa
                            && matches!(op, TextAttention { .. })
                            && causal
                            && q == k
                            && heads > kv
                            && len >= 131_072 =>
                    {
                        launch!("sdpa_text128", params, grid(q.div_ceil(16) * heads))
                    }
                    (true, 128)
                        if !causal
                            && heads == kv
                            && (self.compensated_attention(128) || legacy.sdpa128(q, k)) =>
                    {
                        launch!("sdpa128", params, grid(q.div_ceil(16) * heads))
                    }
                    (true, 128) if self.device.shuffle && causal && k <= 32 && q == k => {
                        launch!("causal_short", params, subgroups)
                    }
                    (true, 128)
                        if (self.device.aligned || legacy.qwen)
                            && causal
                            && (33..=1024).contains(&k)
                            && q == k =>
                    {
                        launch!("causal_long", params, subgroups)
                    }
                    (true, 128)
                        if !causal
                            && self.device.cooperative
                            && q.is_multiple_of(4)
                            && k.is_multiple_of(2) =>
                    {
                        launch!("attention_tile", params, grid(rows.div_ceil(16)))
                    }
                    (true, 64)
                        if self.compensated_attention(64)
                            && matches!(op, TextAttention { .. })
                            && !causal
                            && heads == kv
                            && (q > 64 || k > 64) =>
                    {
                        launch!("sdpa_text64", params, grid(q.div_ceil(16) * heads))
                    }
                    (true, 64)
                        if self.compensated_attention(64)
                            && !causal
                            && heads == kv
                            && (self.device.aligned || legacy.adapter || (q <= 64 && k <= 64)) =>
                    {
                        launch!("sdpa64", params, grid(q.div_ceil(16) * heads))
                    }
                    (true, 64) => launch!("attn64", params, subgroups),
                    (true, 128) => launch!("attn128", params, subgroups),
                    (true, 384) if self.device.wide_subgroup32 => {
                        launch!("attn384", params, subgroups)
                    }
                    _ => launch!("attention", params, grid(rows)),
                }
            }
            _ => {
                let precise = usize::from(self.device.shuffle);
                let (id, a, b, c, d, e, alpha) = match op {
                    Add { width, alpha } => (0, width, 0, 0, 0, 0, alpha),
                    Gate { width } => (1, width, 0, 0, 0, 0, 0.),
                    Silu => (2, 0, 0, precise, 0, 0, 0.),
                    Swiglu => (3, 0, 0, precise, 0, 0, 0.),
                    Gelu => (4, 0, 0, precise, 0, 0, 0.),
                    TextRope { heads, dim } => (5, heads, dim, 2, 0, 0, 0.),
                    Rope { heads, dim } => (5, heads, dim, precise, 0, 0, 0.),
                    Im2Col {
                        h,
                        w,
                        c,
                        factor,
                        offset,
                    } => (6, h, w, c, factor, offset, 0.),
                    Slice {
                        stride,
                        start,
                        width,
                    } => (7, stride, start, width, 0, 0, 0.),
                    HalfAdd { width } => (10, width, 0, 0, 0, 0, 0.),
                    RoundF16 => (9, 0, 0, 0, 0, 0, 0.),
                    TextGemm { .. }
                    | TextBiasGemm { .. }
                    | HalfAttention { .. }
                    | HalfGelu
                    | MixedGemm { .. }
                    | GemmGelu { .. }
                    | HalfGemm { .. }
                    | HalfIm2Col { .. }
                    | Gemm { .. }
                    | Int8 { .. }
                    | Fp8 { .. }
                    | Ggml { .. }
                    | Rms { .. }
                    | RmsRope { .. }
                    | HalfRmsRope { .. }
                    | Ada { .. }
                    | HalfAda { .. }
                    | TextAttention { .. }
                    | Attention { .. } => {
                        unreachable!()
                    }
                };
                let params = [
                    len as u32,
                    id,
                    a as u32,
                    b as u32,
                    c as u32,
                    d as u32,
                    e as u32,
                    alpha.to_bits(),
                ];
                launch!("point", params, grid(len.div_ceil(256)));
            }
        }
        Ok(out)
    }
}
