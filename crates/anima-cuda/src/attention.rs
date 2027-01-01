//! Sliced FP32 attention for long image sequences. Keeping Q, K and V in
//! [sequence,head,feature] avoids explicit transposes and extra device copies.
use super::*;

impl Cuda {
    pub(super) fn sliced_attention(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        op: Op,
    ) -> Result<()> {
        let (Op::Attention {
            q: rows,
            k: keys,
            heads,
            kv,
            dim,
            causal: false,
        }
        | Op::TextAttention {
            q: rows,
            k: keys,
            heads,
            kv,
            dim,
            causal: false,
        }) = op
        else {
            bail!("expected noncausal attention")
        };
        ensure!(heads == kv, "sliced attention requires equal head counts");
        let s = &self.stream;
        let stride = (heads * dim) as i32;
        // At 16 heads, a 32 MiB score slice leaves room in the 64 MiB L2
        // for Q/K/V. Keep the larger slice for 4096 keys where SGEMM has
        // too few query rows and for VAE, whose SGEMM may change reduction
        // order with slice height. Only split full, known DiT tiles.
        let capacity = if self.large_l2
            && self.register_softmax
            && heads == 16
            && dim == 128
            && matches!(keys, 512 | 1024)
            && rows.is_multiple_of(524288 / keys)
        {
            self.score_capacity.min(8 * 1024 * 1024)
        } else {
            self.score_capacity
        };
        let block = rows.min(capacity / (heads * keys));
        ensure!(block > 0, "attention slice exceeds memory limit");
        let (one, zero) = (1f32, 0f32);
        let scale = 1. / (dim as f32).sqrt();
        let function = match (self.register_softmax, keys) {
            (true, 512) => "softmax_512",
            (true, 1024) => "softmax_1024",
            (true, 2048) => "softmax_2048",
            (true, 4096) => "softmax_4096",
            _ => "row_softmax",
        };
        let softmax = self.module.load_function(function)?;
        use cublasOperation_t::{CUBLAS_OP_N as n, CUBLAS_OP_T as t};
        // SAFETY: Op::validate proved all four packed matrices fit their buffers.
        // Tiles cover disjoint query rows with stride heads*dim. Each batch
        // head starts at h*dim. Work uses exactly heads*count*keys floats and
        // each command follows the previous write on the same stream.
        unsafe {
            let mut work = self.stream_alloc::<f32>(block * heads * keys)?;
            self.temporary(4 * (y.len() + work.len()));
            let (qp, _q) = q.device_ptr(s);
            let (kp, _k) = k.device_ptr(s);
            let (vp, _v) = v.device_ptr(s);
            let (yp, _y) = y.device_ptr_mut(s);
            for row in (0..rows).step_by(block) {
                let offset = row * heads * dim;
                let count = block.min(rows - row);
                let batches = heads as i32;
                let pitch = (keys * count) as i64;
                {
                    let (tmp, _tmp) = work.device_ptr_mut(s);
                    let _event = self.measure("cublas.sgemm_qk", Some(op), 0)?;
                    cublas::result::sgemm_strided_batched(
                        *self.blas.handle(),
                        t,
                        n,
                        keys as i32,
                        count as i32,
                        dim as i32,
                        &scale,
                        kp as *const f32,
                        stride,
                        dim as i64,
                        (qp as *const f32).wrapping_add(offset),
                        stride,
                        dim as i64,
                        &zero,
                        tmp as *mut f32,
                        keys as i32,
                        pitch,
                        batches,
                    )?;
                }
                let event = self.measure(function, Some(op), 0)?;
                s.launch_builder(&softmax)
                    .arg(&mut work)
                    .arg(&(keys as i32))
                    .launch(LaunchConfig {
                        grid_dim: ((heads * count) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                drop(event);
                let (tmp, _tmp) = work.device_ptr(s);
                let _event = self.measure("cublas.sgemm_pv", Some(op), 0)?;
                cublas::result::sgemm_strided_batched(
                    *self.blas.handle(),
                    n,
                    n,
                    dim as i32,
                    count as i32,
                    keys as i32,
                    &one,
                    vp as *const f32,
                    stride,
                    dim as i64,
                    tmp as *const f32,
                    keys as i32,
                    pitch,
                    &zero,
                    (yp as *mut f32).wrapping_add(offset),
                    stride,
                    dim as i64,
                    batches,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn probe(count: usize, mut state: u32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / 4194304. - 2.
            })
            .collect()
    }

    #[test]
    #[ignore = "requires CUDA SM80+ with compensated attention"]
    fn text_causal_gqa_tails() -> Result<()> {
        let gpu = Cuda::new(0)?;
        if !gpu.compensated || !gpu.sliced {
            return Ok(());
        }
        let (heads, kv, dim) = (16, 8, 128);
        for rows in [64, 65, 127, 128, 129, 687] {
            // Zero scores and a single unit impulse per channel give an
            // exact prefix oracle. Vary the impulse across K/V heads.
            let len = rows * heads * dim;
            let q = gpu.upload(&vec![0.; len])?;
            let k = gpu.upload(&vec![0.; rows * kv * dim])?;
            let mut values = vec![0.; rows * kv * dim];
            let at = |h: usize, d: usize| (h * 31 + d * 11) % rows;
            for h in 0..kv {
                for d in 0..dim {
                    values[(at(h, d) * kv + h) * dim + d] = 1.;
                }
            }
            let v = gpu.upload(&values)?;
            let op = Op::TextAttention {
                q: rows,
                k: rows,
                heads,
                kv,
                dim,
                causal: true,
            };
            let out = gpu.run(op, &[&q, &k, &v], len)?;
            for (i, actual) in gpu.read(&out, len)?.into_iter().enumerate() {
                let row = i / (heads * dim);
                let h = i / dim % heads / (heads / kv);
                let expected = if at(h, i % dim) <= row {
                    1. / (row + 1) as f32
                } else {
                    0.
                };
                assert_eq!(actual, expected, "rows={rows}, output={i}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn padded_kv_matches_dense() -> Result<()> {
        let mut gpu = Cuda::new(0)?;
        if !gpu.compensated {
            return Ok(());
        }
        let (heads, dim, q, k) = (3, 128, 17, 512);
        let n = heads * dim * q;
        let x = gpu.upload(&probe(n, 10))?;
        let op = Op::Attention {
            q,
            k,
            heads,
            kv: heads,
            dim,
            causal: false,
        };
        for active in [0, 1, 31, 32, 33, 127, 128, 129, 512] {
            let mut keys = probe(heads * dim * active, 12);
            let mut values = probe(heads * dim * active, 13);
            keys.resize(heads * dim * k, 0.);
            values.resize(heads * dim * k, 0.);
            // Check tails where the final nonzero row only belongs to V.
            if active == 33 || active == 129 {
                keys[(active - 1) * heads * dim..].fill(0.);
            }
            let keys = gpu.upload(&keys)?;
            let values = gpu.upload(&values)?;
            let args = [&x, &keys, &values];
            gpu.sparse_tail = false;
            let dense = gpu.run(op, &args, n)?;
            gpu.sparse_tail = true;
            let sparse = gpu.run(op, &args, n)?;
            assert_eq!(
                gpu.read(&dense, n)?,
                gpu.read(&sparse, n)?,
                "active {active}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn register_softmax_matches_generic() -> Result<()> {
        let mut gpu = Cuda::new(0)?;
        gpu.compensated = false;
        for (rows, keys, heads) in [
            (513, 512, 2),
            (513, 1024, 2),
            (513, 2048, 2),
            (513, 4096, 2),
            (1024, 1024, 16),
            (2048, 512, 16),
        ] {
            let dim = 128;
            let n = rows * heads * dim;
            let q = gpu.upload(&probe(n, 10))?;
            let k = gpu.upload(&probe(keys * heads * dim, 11))?;
            let v = gpu.upload(&probe(keys * heads * dim, 12))?;
            let op = Op::Attention {
                q: rows,
                k: keys,
                heads,
                kv: heads,
                dim,
                causal: false,
            };
            gpu.score_capacity = if heads == 2 {
                256 * heads * keys
            } else {
                16 << 20
            };
            gpu.large_l2 = true;
            gpu.register_softmax = false;
            let reference = gpu.run(op, &[&q, &k, &v], n)?;
            let expected = gpu.read(&reference, n)?;
            gpu.register_softmax = true;
            let optimized = gpu.run(op, &[&q, &k, &v], n)?;
            let actual = gpu.read(&optimized, n)?;
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{keys} keys: changed attention results"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an idle CUDA device"]
    fn profile_attention() -> Result<()> {
        let mut gpu = Cuda::new(0)?;
        gpu.compensated = false;
        gpu.large_l2 = false; // profile the explicit slice sizes below
        for (rows, keys, heads, dim, reps) in [
            (1024, 512, 16, 128, 64),
            (1024, 1024, 16, 128, 64),
            (4096, 512, 16, 128, 16),
            (4096, 4096, 16, 128, 5),
            (4096, 4096, 1, 384, 16),
        ] {
            let n = rows * heads * dim;
            let q = gpu.upload(&probe(n, 10))?;
            let k = gpu.upload(&probe(keys * heads * dim, 11))?;
            let v = gpu.upload(&probe(keys * heads * dim, 12))?;
            let op = Op::Attention {
                q: rows,
                k: keys,
                heads,
                kv: heads,
                dim,
                causal: false,
            };
            let mut reference = Vec::new();
            for (registers, mb) in [(false, 64), (true, 64), (true, 32), (true, 16), (true, 8)] {
                gpu.score_capacity = mb * 256 * 1024;
                gpu.register_softmax = registers;
                let result = gpu.run(op, &[&q, &k, &v], n)?;
                let actual = gpu.read(&result, n)?;
                if reference.is_empty() {
                    reference = actual.clone()
                }
                let max_error = reference
                    .iter()
                    .zip(actual)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f32::max);
                gpu.sync()?;
                let start = Instant::now();
                for _ in 0..reps {
                    gpu.run(op, &[&q, &k, &v], n)?;
                }
                gpu.sync()?;
                let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
                println!(
                    "q={rows} k={keys} d={dim} registers={registers} MiB={mb} us={us:.1} max={max_error}"
                );
            }
        }
        Ok(())
    }
}
