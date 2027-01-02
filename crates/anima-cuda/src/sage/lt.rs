//! Probe the installed cuBLASLt on real, bias-free first-block projections.
//! A fixed column-major TN layout interprets contiguous [M,K] and [N,K].
use anyhow::{Result, ensure};
use cudarc::{
    cublaslt::{result as lt, sys::*},
    driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut, sys::CUevent_flags},
};
use serde_json::json;
use std::{cell::RefCell, mem::MaybeUninit, rc::Rc, sync::Arc};

pub(super) const LIMIT: usize = 32 << 20;
const CANDIDATES: usize = 16;
const FP32: cudaDataType = cudaDataType_t::CUDA_R_32F;

macro_rules! owned {
    ($name:ident, $kind:ty, $drop:ident) => {
        struct $name($kind);
        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: private sole owner of a successfully constructed host
                // object. All descriptor borrows have ended, including on error.
                let _ = unsafe { lt::$drop(self.0) };
            }
        }
    };
}
owned!(Handle, cublasLtHandle_t, destroy_handle);
owned!(Layout, cublasLtMatrixLayout_t, destroy_matrix_layout);
owned!(Desc, cublasLtMatmulDesc_t, destroy_matmul_desc);
owned!(Pref, cublasLtMatmulPreference_t, destroy_matmul_pref);

// A plan owns only host descriptors and algorithm metadata. No tensor,
// workspace address or stream is captured. The BF16 layout is always TN,
// FP32 accumulate, beta=0, no bias. Decoder and DiT have separate sessions.
const PLAN_LIMIT: usize = 64;
struct ProjectionPlan {
    a: Layout,
    b: Layout,
    c: Layout,
    d: Desc,
    algos: [MaybeUninit<Algorithm>; CANDIDATES],
    count: usize,
}
pub struct Session {
    plans: Vec<([usize; 3], ProjectionPlan)>,
    conv_mask: Option<u32>,
    log_conv: bool,
    handle: Handle,
    // The two handles retain different reduction policies. Their exclusive
    // host loans and common CUDA stream serialize scratch access without
    // a device-wide synchronization between projection and decoding.
    scratch: Rc<RefCell<CudaSlice<u8>>>,
    stream: Arc<CudaStream>,
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

type Algorithm = cublasLtMatmulHeuristicResult_t;
use cublasLtMatmulAlgoConfigAttributes_t as Attr;
fn attribute(algo: &Algorithm, attr: Attr) -> Result<u32> {
    let mut result = 0u32;
    let mut size = 0;
    // SAFETY: all requested attributes are 32-bit integer values. Both
    // naturally aligned out parameters remain live during this host call.
    unsafe {
        cublasLtMatmulAlgoConfigGetAttribute(
            &algo.algo,
            attr,
            (&raw mut result).cast(),
            size_of_val(&result),
            &mut size,
        )
        .result()?;
    }
    ensure!(size == 4, "invalid cuBLASLt algorithm attribute size");
    Ok(result)
}

#[derive(Clone, Copy)]
pub enum Dtype {
    BF16,
    FP16,
}

impl Dtype {
    pub fn name(self) -> &'static str {
        match self {
            Self::BF16 => "bfloat16",
            Self::FP16 => "float16",
        }
    }
}
pub struct Trial<'a> {
    pub case: &'a str,
    pub expected: &'a [u16],
}

impl Session {
    pub fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        // SAFETY: cudarc probes the platform cuBLASLt library candidates.
        ensure!(unsafe { is_culib_present() }, "cuBLASLt required");
        Ok(Self {
            plans: Vec::new(),
            conv_mask: None,
            log_conv: false,
            handle: Handle(lt::create_handle()?),
            scratch: Rc::new(RefCell::new(stream.alloc_zeros(LIMIT)?)),
            stream: stream.clone(),
        })
    }

    pub fn decoder(&self, stream: &Arc<CudaStream>) -> Result<Self> {
        ensure!(
            Arc::ptr_eq(&self.stream, stream),
            "Lt workspace belongs to another stream"
        );
        Ok(Self {
            plans: Vec::new(),
            // Force full channel reduction before rounding to BF16. The
            // DiT handle must never inherit this restriction from the VAE.
            conv_mask: Some(0),
            log_conv: std::env::var_os("ANIMA_SAGE_VAE_TRACE").is_some(),
            handle: Handle(lt::create_handle()?),
            scratch: self.scratch.clone(),
            stream: self.stream.clone(),
        })
    }

    fn query(&self, [m, n, k]: [usize; 3], dtype: Dtype, trial: bool) -> Result<ProjectionPlan> {
        let kind = match dtype {
            Dtype::BF16 => cudaDataType_t::CUDA_R_16BF,
            Dtype::FP16 => cudaDataType_t::CUDA_R_16F,
        };
        let a = Layout(lt::create_matrix_layout(
            kind, k as u64, n as u64, k as i64,
        )?);
        let b = Layout(lt::create_matrix_layout(
            kind, k as u64, m as u64, k as i64,
        )?);
        let c = Layout(lt::create_matrix_layout(
            kind, n as u64, m as u64, n as i64,
        )?);
        let d = Desc(lt::create_matmul_desc(
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            FP32,
        )?);
        let p = Pref(lt::create_matmul_pref()?);
        let transpose = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
        let limit = LIMIT as u64;
        let mut algos = [MaybeUninit::<Algorithm>::zeroed(); CANDIDATES];
        let requested = if trial { CANDIDATES } else { 1 };
        let mut count = 0;
        // SAFETY: typed host parameters match cuBLASLt's ABI. The output
        // array has capacity for requested results and all live layouts
        // match the bounded device allocations. No data pointers are retained.
        unsafe {
            lt::set_matmul_desc_attribute(
                d.0,
                cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                (&raw const transpose).cast(),
                size_of_val(&transpose),
            )?;
            lt::set_matmul_pref_attribute(
                p.0,
                cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&raw const limit).cast(),
                size_of_val(&limit),
            )?;
            if let Some(mask) = self.conv_mask {
                lt::set_matmul_pref_attribute(
                    p.0,
                    cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    (&raw const mask).cast(),
                    size_of_val(&mask),
                )?;
            }
            cublasLtMatmulAlgoGetHeuristic(
                self.handle.0,
                d.0,
                a.0,
                b.0,
                c.0,
                c.0,
                p.0,
                requested as i32,
                algos.as_mut_ptr().cast(),
                &mut count,
            )
            .result()?;
        }
        ensure!(
            count > 0 && count as usize <= requested,
            "no usable algorithm"
        );
        Ok(ProjectionPlan {
            a,
            b,
            c,
            d,
            algos,
            count: count as usize,
        })
    }

    pub fn project(
        &mut self,
        x: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        [m, n, k]: [usize; 3],
        dtype: Dtype,
        trial: Option<Trial<'_>>,
    ) -> Result<CudaSlice<u16>> {
        ensure!(
            [m, n, k].iter().all(|d| (1..=8192).contains(d))
                && x.len() == m * k
                && w.len() == n * k
                && trial.as_ref().is_none_or(|t| t.expected.len() == m * n),
            "invalid projection shape"
        );
        let stream = &self.stream;
        ensure!(
            Arc::ptr_eq(stream, x.stream()) && Arc::ptr_eq(stream, w.stream()),
            "input must belong to this stream"
        );
        // SAFETY: 1..=8192 bounds m*n*2 bytes even on 32-bit hosts.
        // A new driver-aligned slice has no aliases. C=D is a dense n x m
        // column-major layout, ld=n. With beta=0 no prior C data is read.
        // At least one successful matmul writes the entire output before
        // any use. On error the slice is dropped unread. The same stream
        // orders all writes, later reads and reclamation via cudarc guards.
        let mut y = unsafe { stream.alloc::<u16>(m * n)? };
        let shape = [m, n, k];
        let cacheable = cfg!(feature = "experimental-sage-plans")
            && matches!(dtype, Dtype::BF16)
            && trial.is_none();
        let cached = cacheable
            .then(|| self.plans.iter().find(|(dims, _)| *dims == shape))
            .flatten();
        let mut fresh = None;
        let plan = if let Some((_, plan)) = cached {
            plan
        } else {
            fresh.insert(self.query(shape, dtype, trial.is_some())?)
        };
        let ProjectionPlan {
            a,
            b,
            c,
            d,
            algos,
            count,
        } = plan;
        let (xp, _x) = x.device_ptr(stream);
        let (wp, _w) = w.device_ptr(stream);
        let mut scratch = self.scratch.try_borrow_mut()?;
        let (work, _work) = scratch.device_ptr_mut(stream);
        let (alpha, beta) = (1f32, 0f32);
        for (index, algo) in algos[..*count].iter().enumerate() {
            // SAFETY: the successful query initialized count entries.
            let algo = unsafe { algo.assume_init_ref() };
            algo.state.result()?;
            ensure!(algo.workspaceSize <= LIMIT, "workspace exceeded");
            if self.conv_mask.is_some() {
                ensure!(
                    attribute(algo, Attr::CUBLASLT_ALGO_CONFIG_SPLITK_NUM)? <= 1,
                    "Wan convolution requires unsegmented K"
                );
            }
            if self.log_conv {
                eprintln!(
                    "vae-lt {m} {n} {k} id={} tile={} split={} scheme={} bytes={}",
                    attribute(algo, Attr::CUBLASLT_ALGO_CONFIG_ID)?,
                    attribute(algo, Attr::CUBLASLT_ALGO_CONFIG_TILE_ID)?,
                    attribute(algo, Attr::CUBLASLT_ALGO_CONFIG_SPLITK_NUM)?,
                    attribute(algo, Attr::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)?,
                    algo.workspaceSize
                );
            }
            let event = || stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT));
            let mut pairs = Vec::new();
            if trial.is_some() {
                for _ in 0..60 {
                    pairs.push((event()?, event()?));
                }
                stream.synchronize()?;
            }
            {
                let (yp, _y) = y.device_ptr_mut(stream);
                for i in 0..pairs.len().max(1) {
                    if let Some((start, _)) = pairs.get(i) {
                        start.record(stream)?;
                    }
                    // SAFETY: the checked shape defines complete contiguous
                    // allocations, all CUDA-aligned. Only C=D aliases (beta=0).
                    // Scratch is exclusively borrowed. Guards order accesses
                    // and release on the same stream. Host descriptors live
                    // through submission, the session synchronizes on drop.
                    unsafe {
                        lt::matmul(
                            self.handle.0,
                            d.0,
                            (&raw const alpha).cast(),
                            (&raw const beta).cast(),
                            wp as *const _,
                            a.0,
                            xp as *const _,
                            b.0,
                            yp as *const _,
                            c.0,
                            yp as *mut _,
                            c.0,
                            &algo.algo,
                            work as *mut _,
                            LIMIT,
                            stream.cu_stream().cast(),
                        )?;
                    }
                    if let Some((_, end)) = pairs.get(i) {
                        end.record(stream)?;
                    }
                }
            }
            if let Some(t) = &trial {
                stream.synchronize()?;
                let values = stream.clone_dtoh(&y)?;
                let errors = values
                    .iter()
                    .zip(t.expected)
                    .filter(|(a, b)| a != b)
                    .count();
                let samples = pairs
                    .iter()
                    .map(|(a, b)| a.elapsed_ms(b))
                    .collect::<Result<Vec<_>, _>>()?;
                println!(
                    "{}",
                    json!({
                        "case":t.case,"m":m,"n":n,"k":k,"dtype":dtype.name(),"index":index,
                        "id":attribute(algo,Attr::CUBLASLT_ALGO_CONFIG_ID)?,
                        "tile":attribute(algo,Attr::CUBLASLT_ALGO_CONFIG_TILE_ID)?,
                        "split":attribute(algo,Attr::CUBLASLT_ALGO_CONFIG_SPLITK_NUM)?,
                        "reduction":attribute(algo,Attr::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)?,
                        "workspace":algo.workspaceSize,"elements":m*n,"mismatches":errors,
                        "warmup_ms":&samples[..10],"event_ms":&samples[10..]
                    })
                );
            }
        }
        // Publish only after all algorithm checks and a successful submit.
        // All BF16 calls here have full CUDA allocations, identical alignment
        // requirements, the same handle, workspace limit and reduction mask.
        if cacheable
            && self.plans.len() < PLAN_LIMIT
            && let Some(plan) = fresh
        {
            self.plans.push((shape, plan));
        }
        Ok(y)
    }
}

#[cfg(all(test, feature = "experimental-sage-plans"))]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;
    use half::bf16;

    #[test]
    #[ignore = "requires SM89 and cuBLASLt"]
    fn reuse_vae_and_dit_plans() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        ensure!(ctx.compute_capability()? == (8, 9));
        let stream = ctx.default_stream();
        let mut dit = Session::new(&stream)?;
        let mut vae = dit.decoder(&stream)?;
        let values = |len: usize, seed: usize| -> Vec<_> {
            (0..len)
                .map(|i| bf16::from_f32(((i * seed % 1031) as f32 - 515.) / 1024.).to_bits())
                .collect()
        };
        for (session, is_vae, n, k) in [(&mut vae, true, 96, 864), (&mut dit, false, 2048, 2048)] {
            for (i, m) in [128, 64, 128].into_iter().enumerate() {
                let dims = [m, n, k];
                let x = stream.clone_htod(&values(m * k, 19 + i))?;
                let w = stream.clone_htod(&values(n * k, 47 + i))?;
                let y = session.project(&x, &w, dims, Dtype::BF16, None)?;
                ensure!(session.plans.len() == (i + 1).min(2));
                let mut control = Session::new(&stream)?;
                if is_vae {
                    control = control.decoder(&stream)?;
                }
                let reference = control.project(&x, &w, dims, Dtype::BF16, None)?;
                ensure!(stream.clone_dtoh(&y)? == stream.clone_dtoh(&reference)?);
                let fp16 = session.project(&x, &w, dims, Dtype::FP16, None)?;
                ensure!(fp16.len() == m * n && session.plans.len() == (i + 1).min(2));
            }
            ensure!(
                session
                    .project(
                        &stream.alloc_zeros(3)?,
                        &stream.alloc_zeros(4)?,
                        [1, 2, 2],
                        Dtype::BF16,
                        None
                    )
                    .is_err()
            );
            ensure!(session.plans.len() == 2);
        }
        ensure!(dit.conv_mask.is_none() && vae.conv_mask == Some(0));
        Ok(())
    }
}
