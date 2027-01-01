//! Avoid two inter-stream events per temporary. Keep host DMA fences enabled.
use super::*;

struct RestoreTracking<'a>(&'a CudaContext);

impl Drop for RestoreTracking<'_> {
    fn drop(&mut self) {
        // SAFETY: the only untracked slice created in this scope is confined
        // to the private engine stream. Transfers are outside this scope.
        unsafe { self.0.enable_event_tracking() }
    }
}

impl Cuda {
    /// # Safety
    /// The allocation is uninitialized. Write every element before reading.
    /// All uses, including frees, must remain ordered on self.stream.
    pub(super) unsafe fn stream_alloc<T: DeviceRepr>(&self, len: usize) -> Result<CudaSlice<T>> {
        let _timer = self
            .profile
            .as_ref()
            .map(|p| p.report.host("buffer.allocate"));
        let ctx = self.stream.context();
        // SAFETY: this CUDA context is private to a thread-confined engine
        // (!Send, !Sync). No stream except self.stream receives these slices.
        // Backend entry points reject other engines' buffers. No host copies
        // or kernel launches occur while tracking is disabled. Restoring on
        // both success and error preserves cudarc's pinned host DMA fences.
        unsafe {
            let _guard = if self.track_all {
                None
            } else {
                ctx.disable_event_tracking();
                Some(RestoreTracking(ctx))
            };
            Ok(self.stream.alloc(len)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn confined_buffers_and_projection_reuse() -> Result<()> {
        let mut engine = Cuda::new(0)?;
        let other = Cuda::new(0)?;
        let (rows, cols) = (8usize, 2048usize);
        let x = engine.upload(
            &(0..rows * cols)
                .map(|i| (i % 73) as f32 / 31.)
                .collect::<Vec<_>>(),
        )?;
        let m = engine.upload(&vec![0f32; cols * 2])?;
        let w = engine.weight(&vec![f16::ONE; cols])?;
        let create = |e: &Cuda| e.run(Op::Ada { width: cols }, &[&x, &m], rows * cols);
        let matmul = |engine: &Cuda, a: &Rc<Allocation>, n| {
            engine.run(
                Op::Gemm {
                    m: n,
                    n: 1,
                    k: cols,
                },
                &[a, &w],
                n,
            )
        };
        let base = engine.memory().0;
        engine.reuse_projection = false;
        let plain = create(&engine)?;
        let plain_result = engine.run(
            Op::Gemm {
                m: rows,
                n: 1,
                k: cols,
            },
            &[&plain, &w],
            rows,
        )?;
        let reference = engine.read(&plain_result, rows)?;
        drop((plain_result, plain));
        assert_eq!(engine.memory().0, base);
        engine.reuse_projection = true;
        let a = create(&engine)?;
        assert!(other.read(&a, 1).is_err());
        assert!(other.concat(&[(&a, 1)]).is_err());
        assert!(other.run(Op::Silu, &[&a], rows * cols).is_err());
        for _ in 0..3 {
            let y = matmul(&engine, &a, rows)?;
            assert_eq!(engine.read(&y, rows)?, reference);
        }
        assert_eq!(engine.memory().0, base + (rows * cols * 6) as u64);
        // Partial matrix views must never reuse a cache of the wrong size.
        let partial = matmul(&engine, &a, rows / 2)?;
        assert_eq!(engine.read(&partial, rows / 2)?.len(), rows / 2);
        drop((partial, a));
        engine.trim()?;
        assert_eq!(engine.memory().0, base);
        assert!(engine.stream.context().is_event_tracking());
        Ok(())
    }
}
