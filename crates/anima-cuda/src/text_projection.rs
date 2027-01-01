//! Strict FP32 accumulation for text and large DiT projections. The default cudarc FP32
//! matmul enables TF32 and gives Ada a 4 MiB workspace. Forge uses strict
//! FP32 and 1 MiB here. The workspace limit changes the split-K reduction.
use super::*;
use cudarc::cublaslt::{result as lt, sys};
use std::cell::RefCell;

const WORKSPACE: usize = 1 << 20;
const FP32: sys::cudaDataType = sys::cudaDataType_t::CUDA_R_32F;

pub(super) struct LtBlas {
    handle: sys::cublasLtHandle_t,
    scratch: RefCell<CudaSlice<u8>>,
    stream: Arc<CudaStream>,
}
impl Drop for LtBlas {
    fn drop(&mut self) {
        // SAFETY: single owner of the live handle from create_handle.
        // The engine stream retains the context and aligned scratch until
        // queued GEMMs complete. Neither is accessible outside this engine.
        let _ = self.stream.synchronize();
        let _ = unsafe { lt::destroy_handle(self.handle) };
    }
}

// Descriptors are host objects. cuBLASLt consumes them during submission.
// A partial construction must release each successful creation exactly once.
struct Layout(sys::cublasLtMatrixLayout_t);
struct Description(sys::cublasLtMatmulDesc_t);
struct Preference(sys::cublasLtMatmulPreference_t);
impl Drop for Layout {
    fn drop(&mut self) {
        // SAFETY: sole owner of a successfully created layout, no live host borrows.
        let _ = unsafe { lt::destroy_matrix_layout(self.0) };
    }
}
impl Drop for Description {
    fn drop(&mut self) {
        // SAFETY: this descriptor is private to one synchronous host submission.
        let _ = unsafe { lt::destroy_matmul_desc(self.0) };
    }
}
impl Drop for Preference {
    fn drop(&mut self) {
        // SAFETY: this preference is uniquely owned and selection has returned.
        let _ = unsafe { lt::destroy_matmul_pref(self.0) };
    }
}
impl Cuda {
    pub(super) fn lt_projection(
        &self,
        x: &Data,
        w: &Data,
        bias: Option<&CudaSlice<f32>>,
        y: &mut CudaSlice<f32>,
        [m, n, k]: [usize; 3],
    ) -> Result<()> {
        if self.lt_blas.get().is_none() {
            // SAFETY: only CUDA installation library candidates are probed.
            ensure!(
                unsafe { sys::is_culib_present() },
                "cuBLASLt 12 required for mixed projections"
            );
            let scratch = RefCell::new(self.stream.alloc_zeros::<u8>(WORKSPACE)?);
            let handle = lt::create_handle()?;
            let (live, peak) = self.counter.get();
            let live = live + WORKSPACE as u64;
            self.counter.set((live, peak.max(live)));
            let _ = self.lt_blas.set(LtBlas {
                handle,
                scratch,
                stream: self.stream.clone(),
            });
        }
        let blas = self
            .lt_blas
            .get()
            .ok_or_else(|| anyhow::anyhow!("missing text GEMM handle"))?;
        // The mixed DiT MLP uses an uninterrupted FP32 accumulator on
        // large projections. No split-K workspace for that path.
        let (kind, (xp, _xp), (wp, _wp)) = match (x, w) {
            (Data::Float(x), Data::Float(w)) if bias.is_some() => {
                (FP32, x.device_ptr(&self.stream), w.device_ptr(&self.stream))
            }
            (Data::Half(x), Data::Half(w)) if bias.is_none() => (
                sys::cudaDataType_t::CUDA_R_16F,
                x.device_ptr(&self.stream),
                w.device_ptr(&self.stream),
            ),
            _ => bail!("invalid cuBLASLt projection operands"),
        };
        let a = Layout(lt::create_matrix_layout(
            kind, k as u64, n as u64, k as i64,
        )?);
        let b = Layout(lt::create_matrix_layout(
            kind, k as u64, m as u64, k as i64,
        )?);
        let out = Layout(lt::create_matrix_layout(
            FP32, n as u64, m as u64, n as i64,
        )?);
        let desc = Description(lt::create_matmul_desc(
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            FP32,
        )?);
        let pref = Preference(lt::create_matmul_pref()?);
        let mut scratch = blas.scratch.borrow_mut();
        let (work, _work) = scratch.device_ptr_mut(&self.stream);
        let (bp, _bp) = bias.map(|v| v.device_ptr(&self.stream)).unzip();
        let (yp, _yp) = y.device_ptr_mut(&self.stream);
        let transpose = cublasOperation_t::CUBLAS_OP_T;
        let epilogue = sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
        let limit = if bias.is_some() { WORKSPACE as u64 } else { 0 };
        let (alpha, beta) = (1f32, 0f32);
        use sys::cublasLtMatmulDescAttributes_t as Attr;
        use sys::cublasLtMatmulPreferenceAttributes_t as Pref;
        // SAFETY: Op::validate bounds m*k, n*k, n and m*n for X, W, bias
        // and the unaliased output. X and W have matching aligned f16 or f32 storage
        // on this engine. Bias and output are aligned FP32. Column-major Y^T[n,m]=W^T @ X has bias length n.
        // Attribute values use the CUDA ABI types and remain live during
        // the calls. Pointer guards order every use (including aligned
        // scratch) on one stream. Only a successful heuristic for these exact
        // descriptors is submitted. C and D coincide with beta zero. The
        // stream releases buffers after use, host guards release descriptors.
        unsafe {
            lt::set_matmul_desc_attribute(
                desc.0,
                Attr::CUBLASLT_MATMUL_DESC_TRANSA,
                (&raw const transpose).cast(),
                size_of_val(&transpose),
            )?;
            if let Some(bp) = bp {
                lt::set_matmul_desc_attribute(
                    desc.0,
                    Attr::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    (&raw const epilogue).cast(),
                    size_of_val(&epilogue),
                )?;
                lt::set_matmul_desc_attribute(
                    desc.0,
                    Attr::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    (&raw const bp).cast(),
                    size_of_val(&bp),
                )?;
            }
            lt::set_matmul_pref_attribute(
                pref.0,
                Pref::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&raw const limit).cast(),
                size_of_val(&limit),
            )?;
            let pick =
                lt::get_matmul_algo_heuristic(blas.handle, desc.0, a.0, b.0, out.0, out.0, pref.0)?;
            ensure!(
                pick.workspaceSize <= limit as usize,
                "cuBLASLt workspace exceeded"
            );
            lt::matmul(
                blas.handle,
                desc.0,
                (&raw const alpha).cast(),
                (&raw const beta).cast(),
                wp as *const _,
                a.0,
                xp as *const _,
                b.0,
                yp as *const _,
                out.0,
                yp as *mut _,
                out.0,
                &pick.algo,
                work as *mut _,
                limit as usize,
                self.stream.cu_stream().cast(),
            )?;
        }
        Ok(())
    }
}
