//! Warm, synchronized kernel microbenchmark. No model files or disk I/O.
use anima_tensor::{Backend, Op};
use anima_vulkan::{Vulkan, devices};
use anyhow::Result;
use half::f16;
use std::time::Instant;

fn main() -> Result<()> {
    let index = std::env::args()
        .nth(1)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    let gpu = Vulkan::new(index)?;
    println!("{}", devices()?[index]);
    println!("Cooperative matrix: {}", gpu.cooperative_matrix());
    for (m, n, k, reps) in [
        (1, 6144, 2048, 32),
        (512, 2048, 2048, 32),
        (1024, 8192, 2048, 16),
        (4096, 2048, 2048, 8),
        (16384, 96, 864, 8),
    ] {
        let a = gpu.upload(&vec![0.125; m * k])?;
        let b = gpu.weight(&vec![f16::from_f32(-0.25); n * k])?;
        let run = || gpu.run(Op::Gemm { m, n, k }, &[&a, &b], m * n);
        let out = run()?;
        let sample = gpu.read(&out, m * n)?;
        assert!(sample.iter().all(|&x| x == -0.03125 * k as f32));
        drop(out);
        let start = Instant::now();
        for _ in 0..reps {
            run()?;
        }
        gpu.sync()?;
        let ms = start.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!(
            "GEMM {m}x{n}x{k} {ms:.4} ms, {:.2} TFLOP/s",
            2e-9 * (m * n * k) as f64 / ms
        );
    }
    for (seq, heads, dim) in [
        (512, 16, 128),
        (1024, 16, 128),
        (4096, 16, 128),
        (4096, 1, 384),
    ] {
        let len = seq * heads * dim;
        let x = gpu.upload(&vec![0.125; len])?;
        let run = || {
            gpu.run(
                Op::Attention {
                    q: seq,
                    k: seq,
                    heads,
                    kv: heads,
                    dim,
                    causal: false,
                },
                &[&x, &x, &x],
                len,
            )
        };
        let out = run()?;
        assert!(
            gpu.read(&out, len)?
                .iter()
                .all(|&x| (x - 0.125).abs() < 1e-5)
        );
        drop(out);
        let start = Instant::now();
        for _ in 0..4 {
            run()?;
        }
        gpu.sync()?;
        println!(
            "Attention {seq}x{heads}x{dim} {:.4} ms",
            start.elapsed().as_secs_f64() * 250.
        );
    }
    println!("Peak tracked {} MiB", gpu.memory().1 >> 20);
    Ok(())
}
