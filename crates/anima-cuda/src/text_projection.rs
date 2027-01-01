//! Strict FP32 accumulation for text and large DiT projections. The default cudarc FP32
//! matmul enables TF32 and gives Ada a 4 MiB workspace. Forge uses strict
//! FP32 and 1 MiB here. The workspace limit changes the split-K reduction.
use super::*;
use cudarc::cublaslt::{result as lt, sys};
use std::cell::RefCell;

const WORKSPACE: usize = 1 << 20;
const FP32: sys::cudaDataType = sys::cudaDataType_t::CUDA_R_32F;

// Each engine may retain one zero-workspace FP16 layout for each of
// the two interleaved DiT projection families. No device pointers or
// values from a previous dispatch are present in these cached plans.
struct Plan {
    shape: [usize; 3],
    a: Layout,
    b: Layout,
    out: Layout,
    desc: Description,
    algo: sys::cublasLtMatmulAlgo_t,
}

pub(super) struct LtBlas {
    plans: Option<RefCell<[Option<Plan>; 2]>>,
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
        self.plans = None;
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
        // SAFETY: private host descriptor, no submission is borrowing it.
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
                plans: std::env::var_os("ANIMA_CUDA_LT_PLAN")
                    .is_some_and(|s| s == "1")
                    .then(RefCell::default),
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
        let (bp, _bp) = bias.map(|v| v.device_ptr(&self.stream)).unzip();
        let (yp, _yp) = y.device_ptr_mut(&self.stream);
        let limit = if bias.is_some() { WORKSPACE as u64 } else { 0 };
        let build = || -> Result<Plan> {
            let _timer = self
                .profile
                .as_ref()
                .map(|p| p.report.host("cublaslt.plan"));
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
            let transpose = cublasOperation_t::CUBLAS_OP_T;
            let epilogue = sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
            use sys::cublasLtMatmulDescAttributes_t as Attr;
            use sys::cublasLtMatmulPreferenceAttributes_t as Pref;
            // SAFETY: the checked operands define exactly these layouts and
            // ABI attributes. Their values live through the host calls. Only an
            // uncached text descriptor receives the guarded FP32 bias pointer.
            // RAII destroys every descriptor on failure, including partial setup.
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
                let pick = lt::get_matmul_algo_heuristic(
                    blas.handle,
                    desc.0,
                    a.0,
                    b.0,
                    out.0,
                    out.0,
                    pref.0,
                )?;
                ensure!(
                    pick.workspaceSize <= limit as usize,
                    "cuBLASLt workspace exceeded"
                );
                Ok(Plan {
                    shape: [m, n, k],
                    a,
                    b,
                    out,
                    desc,
                    algo: pick.algo,
                })
            }
        };
        // TextBiasGemm embeds a new bias pointer on every submission. Only
        // HalfGemm reaches the cache: contiguous, equally aligned allocations,
        // TN, FP32 accumulation and output, no epilogue, zero workspace.
        let mut plans = blas
            .plans
            .as_ref()
            .filter(|_| bp.is_none())
            .map(RefCell::borrow_mut);
        let no_cache = plans.is_none();
        let temporary;
        let plan = if let Some(slots) = plans.as_mut() {
            let slot = &mut slots[usize::from(k == 8192)];
            if slot.as_ref().is_none_or(|p| p.shape != [m, n, k]) {
                *slot = Some(build()?);
            } else if let Some(p) = &self.profile {
                p.report.count("lt_plan_hits", 1);
            }
            slot.as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing cuBLASLt plan"))?
        } else {
            temporary = build()?;
            &temporary
        };
        let mut scratch = no_cache.then(|| blas.scratch.borrow_mut());
        let (work, _work) = scratch
            .as_mut()
            .map(|s| s.device_ptr_mut(&self.stream))
            .unzip();
        let (alpha, beta) = (1f32, 0f32);
        // SAFETY: Op::validate bounds m*k, n*k, n and m*n. All operands
        // belong to this engine. Column-major Y^T[n,m]=W^T @ X uses fresh
        // aligned outputs, C=D and beta=0. Only a checked zero-workspace
        // algorithm gets a null scratch pointer. Device guards order use and
        // release on this one stream. The engine-local plan borrow lasts
        // through submission. The host descriptors can then be destroyed.
        unsafe {
            lt::matmul(
                blas.handle,
                plan.desc.0,
                (&raw const alpha).cast(),
                (&raw const beta).cast(),
                wp as *const _,
                plan.a.0,
                xp as *const _,
                plan.b.0,
                yp as *const _,
                plan.out.0,
                yp as *mut _,
                plan.out.0,
                &plan.algo,
                work.unwrap_or_default() as *mut _,
                limit as usize,
                self.stream.cu_stream().cast(),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA and cuBLASLt"]
    fn zero_workspace_plan_reuse() -> Result<()> {
        let mut gpu = Cuda::new(0)?;
        let n = 2048;
        let project = |gpu: &Cuda, m, k, value| -> Result<()> {
            let x = gpu.weight(&vec![f16::from_f32(value); m * k])?;
            let w = gpu.weight(&vec![f16::ONE; n * k])?;
            let y = gpu.run(Op::HalfGemm { m, n, k }, &[&x, &w], m * n)?;
            let expected = (value * k as f32).to_bits();
            assert!(gpu.read(&y, m * n)?.iter().all(|f| f.to_bits() == expected));
            Ok(())
        };
        // Initialize the handle, then exercise reuse independently of the environment.
        project(&gpu, 384, 2048, 0.25)?;
        gpu.lt_blas.get_mut().unwrap().plans = Some(RefCell::default());
        for m in [768, 1536, 768] {
            project(&gpu, m, 2048, 0.5)?;
            project(&gpu, m, 8192, -0.5)?;
            let slots = gpu.lt_blas.get().unwrap().plans.as_ref().unwrap();
            let before = slots
                .borrow()
                .each_ref()
                .map(|slot| slot.as_ref().unwrap().desc.0);
            // A text submission must not replace either slot or retain bias.
            let x = gpu.upload(&vec![1.0; 9 * 1024])?;
            let w = gpu.upload(&vec![0.0; 1024 * 1024])?;
            for value in [-1.0, 2.0] {
                let bias = gpu.upload(&vec![value; 1024])?;
                let op = Op::TextBiasGemm {
                    m: 9,
                    n: 1024,
                    k: 1024,
                };
                let y = gpu.run(op, &[&x, &w, &bias], 9 * 1024)?;
                assert!(gpu.read(&y, 9 * 1024)?.iter().all(|&z| z == value));
            }
            project(&gpu, m, 2048, -0.25)?;
            project(&gpu, m, 8192, 0.25)?;
            for (i, k) in [2048, 8192].into_iter().enumerate() {
                let plans = slots.borrow();
                let p = plans[i].as_ref().unwrap();
                assert_eq!(p.shape, [m, n, k]);
                assert_eq!(p.desc.0, before[i]);
            }
        }
        Ok(())
    }
}
