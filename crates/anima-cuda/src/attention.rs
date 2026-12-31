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
        let Op::Attention {
            q: rows,
            k: keys,
            heads,
            kv,
            dim,
            causal: false,
        } = op
        else {
            bail!("expected noncausal attention")
        };
        ensure!(heads == kv, "sliced attention requires equal head counts");
        let s = &self.stream;
        let stride = (heads * dim) as i32;
        let block = rows.min(16 * 1024 * 1024 / (heads * keys));
        ensure!(block > 0, "attention slice exceeds memory limit");
        let (one, zero) = (1f32, 0f32);
        let scale = 1. / (dim as f32).sqrt();
        let softmax = self.module.load_function("row_softmax")?;
        use cublasOperation_t::{CUBLAS_OP_N as n, CUBLAS_OP_T as t};
        // SAFETY: Op::validate proved all four packed matrices fit their buffers.
        // Tiles cover disjoint query rows with stride heads*dim. Each batch
        // head starts at h*dim. Work uses exactly heads*count*keys floats and
        // each command follows the previous write on the same stream.
        unsafe {
            let mut work = s.alloc::<f32>(block * heads * keys)?;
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
                s.launch_builder(&softmax)
                    .arg(&mut work)
                    .arg(&(keys as i32))
                    .launch(LaunchConfig {
                        grid_dim: ((heads * count) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                let (tmp, _tmp) = work.device_ptr(s);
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
