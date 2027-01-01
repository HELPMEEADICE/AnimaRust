//! Bias-free cuBLASLt projection and independent algorithm trials.
//! A fixed column-major TN layout interprets contiguous [M,K] and [N,K].
use anyhow::{Result, ensure};
use cudarc::{
    cublaslt::{result as lt, sys::*},
    driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut, sys::CUevent_flags},
};
use serde_json::json;
use std::{
    collections::{HashMap, hash_map::Entry},
    mem::MaybeUninit,
    sync::Arc,
};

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

// A session owns one device, stream, handle and LIMIT-byte workspace.
// Only M/N/K and operand type vary. Layout is contiguous TN with FP32
// accumulation, host scalars, no bias, C=D and no auxiliary epilogue.
// Plans store host descriptors and algorithms, never device addresses.
type Plans = HashMap<([usize; 3], Dtype), Plan>;

pub struct Session {
    // Drop descriptors before their handle, after Drop has drained the stream.
    plans: Option<Plans>,
    no_zero: bool,
    handle: Handle,
    scratch: CudaSlice<u8>,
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

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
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
        let enabled = |name| std::env::var_os(name).is_some_and(|v| v == "1");
        Ok(Self {
            plans: enabled("ANIMA_SAGE_LT_PLAN").then(Plans::new),
            no_zero: enabled("ANIMA_SAGE_LT_NO_ZERO"),
            handle: Handle(lt::create_handle()?),
            scratch: stream.alloc_zeros(LIMIT)?,
            stream: stream.clone(),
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
        let mut y = if self.no_zero {
            // SAFETY: 1..=8192 bounds m*n*2 bytes even on 32-bit hosts.
            // A new driver-aligned slice has no aliases. C=D is a dense n x m
            // column-major layout, ld=n. With beta=0 no prior C data is read.
            // At least one successful matmul writes the entire output before
            // any use. On error the slice is dropped unread. The same stream
            // orders all writes, later reads and reclamation via cudarc guards.
            unsafe { stream.alloc::<u16>(m * n)? }
        } else {
            stream.alloc_zeros::<u16>(m * n)?
        };
        let local;
        let plan: &Plan = if let (Some(plans), None) = (&mut self.plans, &trial) {
            match plans.entry(([m, n, k], dtype)) {
                Entry::Occupied(p) => p.into_mut(),
                Entry::Vacant(p) => p.insert(Plan::new(&self.handle, [m, n, k], dtype, false)?),
            }
        } else {
            // A trial always performs the full independent heuristic query.
            // It cannot observe or replace the selected production algorithm.
            local = Plan::new(&self.handle, [m, n, k], dtype, trial.is_some())?;
            &local
        };
        let (xp, _x) = x.device_ptr(stream);
        let (wp, _w) = w.device_ptr(stream);
        let (work, _work) = self.scratch.device_ptr_mut(stream);
        let (alpha, beta) = (1f32, 0f32);
        for (index, algo) in std::iter::once(&plan.first).chain(&plan.extra).enumerate() {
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
                    // Scratch belongs to this session. Guards order accesses
                    // and release on the same stream. Host descriptors live
                    // through submission, the session synchronizes on drop.
                    unsafe {
                        lt::matmul(
                            self.handle.0,
                            plan.d.0,
                            (&raw const alpha).cast(),
                            (&raw const beta).cast(),
                            wp as *const _,
                            plan.a.0,
                            xp as *const _,
                            plan.b.0,
                            yp as *const _,
                            plan.c.0,
                            yp as *mut _,
                            plan.c.0,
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
        Ok(y)
    }
}

struct Plan {
    a: Layout,
    b: Layout,
    c: Layout,
    d: Desc,
    first: Algorithm,
    // Empty without a trial, so the normal path needs no candidate list allocation.
    extra: Vec<Algorithm>,
}

impl Plan {
    fn new(handle: &Handle, [m, n, k]: [usize; 3], dtype: Dtype, trial: bool) -> Result<Self> {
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
            cublasLtMatmulAlgoGetHeuristic(
                handle.0,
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
        let read = |slot: &MaybeUninit<Algorithm>| -> Result<Algorithm> {
            // SAFETY: the query succeeded and count is in 1..=requested.
            // Only this initialized prefix of the aligned host array is read.
            // Each result is a copyable value independent of the preference
            // object and survives its release at the end of this function.
            let algo = unsafe { *slot.assume_init_ref() };
            algo.state.result()?;
            ensure!(algo.workspaceSize <= LIMIT, "workspace exceeded");
            Ok(algo)
        };
        Ok(Self {
            a,
            b,
            c,
            d,
            first: read(&algos[0])?,
            extra: algos[1..count as usize]
                .iter()
                .map(read)
                .collect::<Result<_>>()?,
        })
    }
}
