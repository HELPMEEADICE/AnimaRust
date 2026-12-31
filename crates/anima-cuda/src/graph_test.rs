//! Driver capture experiment. Fixed allocation addresses, no CPU reads or
//! allocations inside capture. Does not enable graph replay for generation.
use super::*;
use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use std::time::Instant;

#[test]
#[ignore = "requires an idle Ampere or newer CUDA GPU"]
fn static_projection_graph() -> Result<()> {
    let gpu = Cuda::new(0)?;
    let s = &gpu.stream;
    let norm = gpu.module.load_function("vector_norm")?;
    let pack = gpu.module.load_function("pack")?;
    let width = 2048;
    let wave = |size: usize| {
        (0..size)
            .map(|i| ((i % 997) as f32 - 499.) / 512.)
            .collect::<Vec<_>>()
    };
    // SAFETY: untracked device buffers are local to this single-stream
    // experiment. Initialize from the host before the first operation and
    // synchronize before reusing any of the host-side inputs.
    let mut scale = unsafe { gpu.stream_alloc::<f32>(3 * width)? };
    let mut weights = unsafe { gpu.stream_alloc::<f16>(width * width)? };
    s.memcpy_htod(&wave(3 * width), &mut scale)?;
    s.memcpy_htod(
        &wave(width * width)
            .into_iter()
            .map(f16::from_f32)
            .collect::<Vec<_>>(),
        &mut weights,
    )?;
    gpu.sync()?;
    for (rows, reps) in [(1, 500), (384, 100), (1024, 100)] {
        let n = rows * width;
        // SAFETY: only the input is read before writing a full result.
        // All buffers remain alive throughout capture and replay.
        let (mut input, mut normalized, mut packed, mut out) = unsafe {
            (
                gpu.stream_alloc::<f32>(n)?,
                gpu.stream_alloc::<f32>(n)?,
                gpu.stream_alloc::<f16>(n)?,
                gpu.stream_alloc::<f32>(n)?,
            )
        };
        s.memcpy_htod(&wave(n), &mut input)?;
        gpu.sync()?;
        let mut enqueue = |x: &CudaSlice<f32>, out: &mut CudaSlice<f32>| -> Result<()> {
            // SAFETY: all buffers and the stream outlive the captured graph.
            // A block owns one full row, with three width-sized modulation
            // vectors. Packing writes every half before cuBLAS reads it.
            unsafe {
                s.launch_builder(&norm)
                    .arg(x)
                    .arg(&scale)
                    .arg(&mut normalized)
                    .arg(&(rows as i32))
                    .arg(&(width as i32))
                    .arg(&1e-6f32)
                    .arg(&1i32)
                    .launch(LaunchConfig {
                        grid_dim: (rows as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                s.launch_builder(&pack)
                    .arg(&normalized)
                    .arg(&mut packed)
                    .arg(&(n as u32))
                    .launch(LaunchConfig::for_num_elems(n as u32))?;
            }
            gpu.gemm_packed(
                &packed,
                &weights,
                out,
                rows as i32,
                width as i32,
                width as i32,
            )
        };
        enqueue(&input, &mut out)?;
        gpu.sync()?;
        let started = Instant::now();
        s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = enqueue(&input, &mut out);
        let graph = s.end_capture(CUgraphInstantiate_flags(0));
        result?;
        let graph = graph?.ok_or_else(|| anyhow::anyhow!("empty projection graph"))?;
        let capture = started.elapsed();
        let mut baseline = None;
        for sign in [1., -1.] {
            let v = wave(n).into_iter().map(|x| x * sign).collect::<Vec<_>>();
            s.memcpy_htod(&v, &mut input)?;
            enqueue(&input, &mut out)?;
            let expected = s.clone_dtoh(&out)?;
            assert!(expected.iter().all(|x| x.is_finite()));
            if let Some(old) = baseline.take() {
                assert!(expected != old);
            }
            s.memset_zeros(&mut out)?;
            graph.launch()?;
            gpu.sync()?;
            assert!(
                s.clone_dtoh(&out)? == expected,
                "graph changed projection data"
            );
            baseline = Some(expected);
        }
        for pass in 0..6 {
            let replay = pass % 2 == 1;
            let t = Instant::now();
            for _ in 0..reps {
                if replay {
                    graph.launch()?
                } else {
                    enqueue(&input, &mut out)?
                }
            }
            gpu.sync()?;
            let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            println!(
                "rows {rows} capture {:.2}us replay {replay} mean {us:.3}us",
                capture.as_secs_f64() * 1e6
            );
        }
    }
    Ok(())
}
