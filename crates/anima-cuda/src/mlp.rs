//! Dense, bias-free mixed DiT expansion. Keep the accumulation in FP32,
//! but store the projection directly in the packed GELU output buffer.
use super::*;

// Shapes with a checked C16/default workspace reduction in cuBLAS 12.
// Do not extrapolate to arbitrary token counts or quantized projections.
pub(super) fn supported(m: usize, n: usize, k: usize) -> bool {
    (n, k) == (8192, 2048)
        && matches!(
            m,
            256 | 384 | 512 | 768 | 1024 | 1536 | 2048 | 2304 | 3952 | 4096 | 4608 | 7904 | 8192
        )
}

impl Cuda {
    fn strict_mlp_handle(&self) -> Result<&CudaBlas> {
        if self.mlp_blas.get().is_none() {
            let blas = CudaBlas::new(self.stream.clone())?;
            // SAFETY: this fresh handle belongs only to this engine and
            // retains its private stream via CudaBlas. Set the valid mode
            // before any submission. CudaBlas destroys the handle once,
            // including on errors. The normal GEMM handle is unchanged.
            unsafe {
                cublasSetMathMode(
                    *blas.handle(),
                    cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
                )
                .result()?;
            }
            let _ = self.mlp_blas.set(blas);
        }
        self.mlp_blas
            .get()
            .ok_or_else(|| anyhow::anyhow!("missing MLP GEMM handle"))
    }

    pub(super) fn gemm_gelu(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f16>,
        [m, n, k]: [usize; 3],
    ) -> Result<Rc<Allocation>> {
        let op = Op::GemmGelu { m, n, k };
        let s = &self.stream;
        let blas = self.strict_mlp_handle()?;
        let len = m * n;
        self.temporary(size_of::<f16>() * (len + m * k));
        // SAFETY: run validated both engine identities, types, all products
        // and the even output length. The fresh CUDA allocation is naturally
        // aligned for 32-bit pairs. GEMM initializes every half before the
        // in-place kernel reads any of them on the same stream. CudaSlice
        // drops are stream ordered, including early returns on failure.
        let mut out = unsafe { self.stream_alloc::<f16>(len)? };
        {
            let packed = self.pack(x, (m * k) as u32)?;
            let (a, _a) = w.device_ptr(s);
            let (b, _b) = packed.device_ptr(s);
            let (c, _c) = out.device_ptr_mut(s);
            let (alpha, beta) = (1f32, 0f32);
            let _event = self.measure("cublas.gemm_ex_mlp16", Some(op), 0)?;
            // SAFETY: column-major Y^T[n,m] = W[n,k] @ X^T[k,m].
            // Inputs are immutable, initialized, aligned FP16 slices with
            // n*k and m*k elements. C is a disjoint m*n FP16 destination,
            // beta=0. Default host-mode FP32 scalars and pointer guards
            // survive submission. Handle, operands and output share s.
            unsafe {
                cublas::result::gemm_ex(
                    *blas.handle(),
                    cublasOperation_t::CUBLAS_OP_T,
                    cublasOperation_t::CUBLAS_OP_N,
                    n as i32,
                    m as i32,
                    k as i32,
                    (&alpha as *const f32).cast(),
                    a as *const _,
                    cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    b as *const _,
                    cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    (&beta as *const f32).cast(),
                    c as *mut _,
                    cudaDataType_t::CUDA_R_16F,
                    n as i32,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )?;
            }
        }
        let count = (len / 2) as u32;
        let fun = self.module.load_function("gelu_inplace")?;
        let _event = self.measure("gelu_inplace", Some(op), 0)?;
        // SAFETY: each thread below count reads and overwrites exactly
        // one disjoint aligned u32 pair in the initialized output. The
        // exclusive slice borrow spans launch and later uses stay on s.
        unsafe {
            s.launch_builder(&fun)
                .arg(&mut out)
                .arg(&count)
                .launch(LaunchConfig::for_num_elems(count))?;
        }
        Ok(self.track(Data::Half(out)))
    }
}

#[cfg(test)]
mod tests {
    use super::supported;

    #[test]
    fn restrict_mlp16_shapes() {
        for m in [384, 1024, 3952, 7904, 8192] {
            assert!(supported(m, 8192, 2048));
        }
        for m in [0, 255, 513, 1025, 16384] {
            assert!(!supported(m, 8192, 2048));
        }
        assert!(!supported(1024, 2048, 8192));
        assert!(!supported(1024, 8192, 1024));
    }
}
