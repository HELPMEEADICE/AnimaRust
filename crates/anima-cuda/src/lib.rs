//! CUDA Driver, NVRTC and cuBLAS. One ordered stream per engine.
mod allocation;
mod attention;
mod ggml;
#[cfg(test)]
mod graph_test;
mod mlp;
mod profile;
pub mod sage;
#[cfg(not(anima_embedded_ptx))]
mod source;
mod text_projection;
use anima_tensor::{Backend, Op};
use anyhow::{Result, bail, ensure};
use cudarc::{
    cublas::{self, CudaBlas, sys::*},
    driver::*,
    nvrtc::Ptx,
};
use half::f16;
use std::{cell::Cell, rc::Rc, sync::Arc};

pub fn devices() -> Result<Vec<String>> {
    // SAFETY: cudarc probes only the platform CUDA driver candidates.
    ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "CUDA driver not found"
    );
    (0..CudaContext::device_count()?)
        .map(|i| {
            let c = CudaContext::new(i as usize)?;
            let (a, b) = c.compute_capability()?;
            Ok(format!(
                "{} sm_{a}{b} {} MiB",
                c.name()?,
                c.total_mem()? >> 20
            ))
        })
        .collect()
}

enum Data {
    Float(CudaSlice<f32>),
    Half(CudaSlice<f16>),
    TextBf16(CudaSlice<u8>),
}
impl Data {
    fn spec(&self) -> (usize, bool) {
        match self {
            Self::Float(x) => (x.len(), false),
            Self::Half(x) => (x.len(), true),
            Self::TextBf16(x) => (x.len() / 2, true),
        }
    }
    fn bytes(&self) -> u64 {
        let (n, h) = self.spec();
        n as u64 * if h { 2 } else { 4 }
    }
}
type Counter = Rc<Cell<(u64, u64)>>;
pub struct Allocation {
    data: Data,
    counter: Counter,
    // A normalized activation may feed Q, K, V and several LoRAs. It owns
    // the optional half copy, so no address-based cache can survive reuse.
    projection: Option<std::cell::OnceCell<Rc<Allocation>>>,
}
impl Allocation {
    fn float(&self) -> Result<&CudaSlice<f32>> {
        match &self.data {
            Data::Float(x) => Ok(x),
            _ => bail!("expected a float activation"),
        }
    }
}
impl Drop for Allocation {
    fn drop(&mut self) {
        let (now, peak) = self.counter.get();
        self.counter.set((now - self.data.bytes(), peak))
    }
}
pub struct Cuda {
    profile: Option<Rc<profile::Profile>>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    mlp_blas: std::cell::OnceCell<CudaBlas>,
    compact_mlp: bool,
    lt_blas: std::cell::OnceCell<text_projection::LtBlas>,
    module: Arc<CudaModule>,
    sliced: bool,
    compensated: bool,
    sparse_tail: bool,
    register_softmax: bool,
    large_l2: bool,
    score_capacity: usize,
    track_all: bool,
    reuse_projection: bool,
    staging: std::cell::RefCell<std::collections::HashMap<usize, PinnedHostSlice<u8>>>,
    counter: Counter,
}
impl Cuda {
    pub fn new(index: usize) -> Result<Self> {
        // SAFETY: the probed drivers and math libraries must come from the trusted
        // system installation. No user-supplied kernel or model path is loaded.
        unsafe {
            ensure!(
                cudarc::driver::sys::is_culib_present(),
                "CUDA driver unavailable. Select --backend vulkan for Vulkan devices"
            );
            ensure!(
                cudarc::cublas::sys::is_culib_present(),
                "cuBLAS 12 unavailable"
            );
            #[cfg(not(anima_embedded_ptx))]
            ensure!(
                cudarc::nvrtc::sys::is_culib_present(),
                "NVRTC 12 unavailable"
            );
        }
        let ctx = CudaContext::new(index)?;
        // Keep event tracking enabled, including for pinned host transfers.
        let stream = ctx.new_stream()?;
        let blas = CudaBlas::new(stream.clone())?;
        let sm = ctx.compute_capability()?;
        let ampere = sm.0 >= 8;
        #[cfg(anima_embedded_ptx)]
        let ptx = Ptx::from_src(if ampere {
            include_str!(concat!(env!("OUT_DIR"), "/compute_80.ptx"))
        } else {
            include_str!(concat!(env!("OUT_DIR"), "/compute_75.ptx"))
        });
        #[cfg(not(anima_embedded_ptx))]
        let ptx: Ptx = cudarc::nvrtc::compile_ptx_with_opts(
            source::SOURCE,
            cudarc::nvrtc::CompileOptions {
                arch: if ampere { Some("compute_80") } else { None },
                ..Default::default()
            },
        )?;
        let module = ctx.load_module(ptx)?;
        Ok(Self {
            profile: profile::Profile::open(&ctx)?.map(Rc::from),
            stream,
            blas,
            mlp_blas: Default::default(),
            compact_mlp: ampere
                && std::env::var_os("ANIMA_CUDA_MLP16").map_or(sm == (8, 9), |v| v == "1"),
            lt_blas: Default::default(),
            module,
            sparse_tail: std::env::var_os("ANIMA_CUDA_DENSE_KV").is_none(),
            compensated: ampere && std::env::var_os("ANIMA_CUDA_SIMT").is_none(),
            sliced: std::env::var_os("ANIMA_ONLINE_ATTENTION").is_none(),
            register_softmax: std::env::var_os("ANIMA_CUDA_BASELINE_ATTN").is_none(),
            large_l2: ctx
                .attribute(
                    cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                )
                .unwrap_or(0)
                >= (64 << 20),
            score_capacity: 16 * 1024 * 1024,
            track_all: std::env::var_os("ANIMA_CUDA_TRACK_ALL").is_some(),
            reuse_projection: std::env::var_os("ANIMA_CUDA_REPACK").is_none(),
            staging: Default::default(),
            counter: Rc::default(),
        })
    }
    fn track(&self, data: Data) -> Rc<Allocation> {
        self.track_output(data, false)
    }
    fn track_output(&self, data: Data, cache: bool) -> Rc<Allocation> {
        let (now, peak) = self.counter.get();
        let next = now + data.bytes();
        self.counter.set((next, peak.max(next)));
        Rc::new(Allocation {
            data,
            counter: self.counter.clone(),
            projection: cache.then(std::cell::OnceCell::new),
        })
    }
    // Account for stream-local scratch and output before the output is promoted
    // into a tracked allocation. Excludes pinned host memory and driver pools.
    fn temporary(&self, bytes: usize) {
        let (now, peak) = self.counter.get();
        self.counter.set((now, peak.max(now + bytes as u64)));
    }
    fn check(&self, a: &Allocation) -> Result<()> {
        ensure!(
            Rc::ptr_eq(&a.counter, &self.counter),
            "buffer from a different CUDA engine"
        );
        Ok(())
    }
    fn expand_text(&self, raw: &CudaSlice<u8>) -> Result<Rc<Allocation>> {
        let groups = raw.len() / 8;
        ensure!(
            Arc::ptr_eq(raw.stream(), &self.stream)
                && raw.len().is_multiple_of(8)
                && (1..=u32::MAX as usize / 8).contains(&groups),
            "invalid compact text allocation"
        );
        let kernel = self.module.load_function("text_bf16_f32")?;
        let _event = self.measure("text.bf16_to_f32", None, 0)?;
        // SAFETY: full CUDA allocations align to uint2 and uint4. A guarded
        // thread reads eight bytes and writes all four FP32 words per group.
        // The byte bound keeps group and element counts in range. No consumer
        // can read the output before launch success. Expansion, BLAS and both
        // allocation releases are ordered on this engine's private stream.
        unsafe {
            let mut dst = self.stream_alloc::<f32>(groups * 4)?;
            self.stream
                .launch_builder(&kernel)
                .arg(raw)
                .arg(&mut dst)
                .arg(&(groups as u32))
                .launch(LaunchConfig::for_num_elems(groups as u32))?;
            Ok(self.track(Data::Float(dst)))
        }
    }
    fn gemm(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f16>,
        y: &mut CudaSlice<f32>,
        op: Op,
    ) -> Result<()> {
        let (m, n, k) = match op {
            Op::Gemm { m, n, k }
            | Op::Int8 { m, n, k, .. }
            | Op::Fp8 { m, n, k, .. }
            | Op::Ggml { m, n, k, .. } => (m, n, k),
            _ => bail!("expected projection with float input"),
        };
        let temp = self.pack(x, (m * k) as u32)?;
        // Attribute GemmEx to the original operation. Only an explicitly
        // prepacked activation should appear as HalfGemm in the report.
        let _event = self.measure("cublas.gemm_ex", Some(op), 0)?;
        self.gemm_packed(&temp, w, y, m as i32, n as i32, k as i32)
    }
    fn pack(&self, x: &CudaSlice<f32>, len: u32) -> Result<CudaSlice<f16>> {
        ensure!(
            len > 0 && len as usize <= x.len(),
            "invalid CUDA pack length"
        );
        let s = &self.stream;
        // SAFETY: pack initializes every output before any read on this stream.
        unsafe {
            let mut temp = self.stream_alloc::<f16>(len as usize)?;
            let pack = self.module.load_function("pack")?;
            let _event = self.measure("pack", None, 0)?;
            s.launch_builder(&pack)
                .arg(x)
                .arg(&mut temp)
                .arg(&len)
                .launch(LaunchConfig::for_num_elems(len))?;
            Ok(temp)
        }
    }
    fn gemm_packed(
        &self,
        temp: &CudaSlice<f16>,
        w: &CudaSlice<f16>,
        y: &mut CudaSlice<f32>,
        m: i32,
        n: i32,
        k: i32,
    ) -> Result<()> {
        let s = &self.stream;
        // SAFETY: run validated dimensions and types. pack initialized m*k
        // values on this stream and the source is immutable. Column-major
        // cuBLAS sees Y^T[n,m]=W[n,k] @ X^T[k,m]. Output is fresh, beta=0.
        debug_assert!(temp.len() >= (m * k) as usize);
        unsafe {
            let (a, _a) = w.device_ptr(s);
            let (b, _b) = temp.device_ptr(s);
            let (c, _c) = y.device_ptr_mut(s);
            let (alpha, beta) = (1f32, 0f32);
            cublas::result::gemm_ex(
                *self.blas.handle(),
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n,
                m,
                k,
                (&alpha as *const f32).cast(),
                a as *const _,
                cudaDataType_t::CUDA_R_16F,
                k,
                b as *const _,
                cudaDataType_t::CUDA_R_16F,
                k,
                (&beta as *const f32).cast(),
                c as *mut _,
                cudaDataType_t::CUDA_R_32F,
                n,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        Ok(())
    }
}
impl Backend for Cuda {
    type Buf = Rc<Allocation>;
    fn profile_label(&self, stage: &'static str) {
        if let Some(profile) = &self.profile {
            profile.report.label(stage);
        }
    }
    fn capabilities(&self) -> anima_tensor::Capabilities {
        let mma = self.sliced && self.compensated;
        anima_tensor::Capabilities {
            half_attention: mma,
            packed_gemm: true,
            compensated: mma,
            native_bf16: self.stream.context().compute_capability().ok() == Some((8, 9)),
            compact_text_bf16: cfg!(feature = "experimental-bf16-text-cache")
                && self.stream.context().compute_capability().ok() == Some((8, 9)),
            gemm: "cuBLAS GemmEx FP16 x FP16 -> FP32, mixed 2048x2048 at M=384/768/1536 uses cuBLASLt without split workspace",
            dense_text: if mma {
                "cuBLAS SGEMM and cuBLASLt FP32 bias epilogue (1 MiB), compensated causal GQA at >=131072 query elements (D=128)"
            } else {
                "cuBLAS SGEMM and cuBLASLt FP32 bias epilogue (1 MiB)"
            },
            packed_mlp: if self.compact_mlp {
                "MLP1 dense eligible M: GemmEx FP16 x FP16, strict FP32 reduction -> FP16 + in-place erf GELU, FP32 output otherwise. MLP2 cuBLASLt FP16 x FP16 -> FP32 (zero workspace on M>=768 N=2048 K=8192), GemmEx otherwise"
            } else {
                "cuBLASLt FP16 x FP16 -> FP32 (zero workspace on M>=768 N=2048 K=8192), GemmEx otherwise"
            },
            attention: if mma {
                "compensated TF32"
            } else if self.sliced {
                "sliced SGEMM / online"
            } else {
                "online FP32"
            },
            mixed_attention: "FP16 MMA m16n8k16, tiled KV for aligned self-attention, online FP32 softmax",
        }
    }
    fn sage_pipeline(
        &self,
        model: &anima_loader::Weights,
        vae: &anima_loader::Weights,
    ) -> Result<Box<dyn anima_tensor::SagePipeline<Self::Buf>>> {
        sage::open(&self.stream, model, vae, self.profile.clone())
    }
    fn device_name(&self) -> String {
        self.stream.context().name().unwrap_or_default()
    }
    fn text_rope(&self, length: usize, dim: usize, theta: f32) -> Result<Self::Buf> {
        let count = anima_tensor::rotary_size(length, dim, theta)?;
        let fun = self.module.load_function("text_angles")?;
        // SAFETY: rotary_size requires a positive even width and a signed 32-bit
        // element count. One thread writes two distinct slots in the current row.
        unsafe {
            let mut dst = self.stream_alloc::<f32>(count)?;
            let _event = self.measure("text_angles", None, 0)?;
            self.stream
                .launch_builder(&fun)
                .arg(&mut dst)
                .arg(&(count as u32))
                .arg(&(dim as i32))
                .arg(&theta)
                .launch(LaunchConfig::for_num_elems((count / 2) as u32))?;
            Ok(self.track(Data::Float(dst)))
        }
    }
    fn dpm_coefficients(&self, grid: &[f32]) -> Result<Option<Vec<[f32; 3]>>> {
        ensure!(
            (2..=1 << 24).contains(&grid.len())
                && grid
                    .windows(2)
                    .all(|w| w[0].is_finite() && w[0] > w[1] && w[1] > 0.),
            "invalid DPM++ sigma grid"
        );
        let n = grid.len() - 1;
        let f = self.module.load_function("dpm_coefficients")?;
        let copy = self.measure("upload", None, size_of_val(grid) as u64)?;
        let input = self.stream.clone_htod(grid)?;
        drop(copy);
        // SAFETY: n+1 ordered, positive entries. One thread writes three
        // coefficients for each interval, with a guarded history lookup.
        unsafe {
            let mut output = self.stream_alloc::<f32>(n * 3)?;
            let kernel = self.measure("dpm_coefficients", None, 0)?;
            self.stream
                .launch_builder(&f)
                .arg(&input)
                .arg(&mut output)
                .arg(&(n as i32))
                .launch(LaunchConfig::for_num_elems(n as u32))?;
            drop(kernel);
            let _event = self.measure("download", None, n as u64 * 12)?;
            Ok(Some(
                self.stream
                    .clone_dtoh(&output)?
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|a| [a[0], a[1], a[2]])
                    .collect(),
            ))
        }
    }
    fn time_features(&self, t: f32) -> Result<Self::Buf> {
        ensure!(t.is_finite(), "invalid time");
        let f = self.module.load_function("timestep")?;
        // SAFETY: four blocks of 256 lanes generate two disjoint 1024-vectors.
        unsafe {
            let mut out = self.stream_alloc::<f32>(2048)?;
            let _event = self.measure("timestep", None, 0)?;
            self.stream
                .launch_builder(&f)
                .arg(&t)
                .arg(&mut out)
                .launch(LaunchConfig {
                    grid_dim: (4, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(self.track(Data::Float(out)))
        }
    }
    fn spatial_angles(&self, phases: &[f32]) -> Result<Self::Buf> {
        let n = phases.len();
        ensure!(
            n > 0 && n.is_multiple_of(64) && n <= i32::MAX as usize / 2,
            "invalid phase table"
        );
        let f = self.module.load_function("image_angles")?;
        let copy = self.measure("upload", None, size_of_val(phases) as u64)?;
        let input = self.stream.clone_htod(phases)?;
        drop(copy);
        // SAFETY: n is a whole number of 64-wide rows. Each lane
        // stores one sine and cosine in different halves of the row.
        unsafe {
            let mut out = self.stream_alloc::<f32>(2 * n)?;
            let _event = self.measure("image_angles", None, 0)?;
            self.stream
                .launch_builder(&f)
                .arg(&input)
                .arg(&mut out)
                .arg(&(n as i32))
                .launch(LaunchConfig::for_num_elems(n as u32))?;
            Ok(self.track(Data::Float(out)))
        }
    }
    fn upload_bf16(&self, bytes: &[u8]) -> Result<Option<Self::Buf>> {
        ensure!(
            !bytes.is_empty() && bytes.len().is_multiple_of(2) && bytes.len() <= u32::MAX as usize,
            "invalid BF16 byte count"
        );
        let n = (bytes.len() / 2) as u32;
        let s = &self.stream;
        let mut staging = self.staging.borrow_mut();
        // SAFETY: pinned allocations are filled before copying. cudarc's host
        // event synchronizes reuse. Both device buffers outlive their commands
        // on the same ordered stream. Every invocation writes exactly n halves.
        unsafe {
            if (524288..=33554432).contains(&bytes.len())
                && !staging.contains_key(&bytes.len())
                && staging.keys().sum::<usize>() + bytes.len() <= 96 << 20
                && let Ok(host) = s.context().alloc_pinned::<u8>(bytes.len())
            {
                staging.insert(bytes.len(), host);
            }
            let temp = if let Some(host) = staging.get_mut(&bytes.len()) {
                host.as_mut_slice()?.copy_from_slice(bytes);
                let _event = self.measure("weight.bf16", None, bytes.len() as u64)?;
                s.clone_htod(host)?
            } else {
                let _event = self.measure("weight.bf16", None, bytes.len() as u64)?;
                s.clone_htod(bytes)?
            };
            let mut out = self.stream_alloc::<f16>(n as usize)?;
            self.temporary(2 * bytes.len());
            let f = self.module.load_function("bf16_to_half")?;
            let _event = self.measure("bf16_to_half", None, 0)?;
            s.launch_builder(&f)
                .arg(&temp)
                .arg(&mut out)
                .arg(&n)
                .launch(LaunchConfig::for_num_elems(n))?;
            Ok(Some(self.track(Data::Half(out))))
        }
    }
    fn trim(&self) -> Result<()> {
        self.sync()?;
        self.staging.borrow_mut().clear();
        Ok(())
    }

    fn available_bytes(&self) -> Option<u64> {
        self.stream
            .context()
            .mem_get_info()
            .ok()
            .map(|(free, _)| free as u64)
    }
    fn upload(&self, data: &[f32]) -> Result<Self::Buf> {
        let _event = self.measure("upload", None, size_of_val(data) as u64)?;
        Ok(self.track(Data::Float(self.stream.clone_htod(data)?)))
    }
    fn cache_text_bf16(&self, bytes: &[u8]) -> Result<Self::Buf> {
        ensure!(
            cfg!(feature = "experimental-bf16-text-cache")
                && !bytes.is_empty()
                && bytes.len().is_multiple_of(8)
                && bytes.len() <= u32::MAX as usize,
            "invalid BF16 text cache request"
        );
        let _event = self.measure("text.bf16_upload", None, bytes.len() as u64)?;
        Ok(self.track(Data::TextBf16(self.stream.clone_htod(bytes)?)))
    }
    fn weight(&self, data: &[f16]) -> Result<Self::Buf> {
        let _event = self.measure("weight", None, size_of_val(data) as u64)?;
        Ok(self.track(Data::Half(self.stream.clone_htod(data)?)))
    }
    fn read(&self, buf: &Self::Buf, len: usize) -> Result<Vec<f32>> {
        self.check(buf)?;
        let x = buf.float()?;
        ensure!(len <= x.len(), "read past end");
        let copy = self.measure("download", None, len as u64 * 4)?;
        let data = self.stream.clone_dtoh(&x.slice(..len))?;
        drop(copy);
        if let Some(p) = &self.profile {
            p.collect()?;
        }
        Ok(data)
    }
    fn sync(&self) -> Result<()> {
        let sync = self.profile.as_ref().map(|p| p.report.host("stream.sync"));
        self.stream.synchronize()?;
        drop(sync);
        if let Some(p) = &self.profile {
            p.collect()?;
        }
        Ok(())
    }
    fn memory(&self) -> (u64, u64) {
        self.counter.get()
    }
    fn concat(&self, chunks: &[(&Self::Buf, usize)]) -> Result<Self::Buf> {
        let mut len = 0usize;
        for &(buf, n) in chunks {
            self.check(buf)?;
            ensure!(
                n > 0 && n <= buf.float()?.len() && n <= i32::MAX as usize - len,
                "invalid chunk"
            );
            len += n;
        }
        ensure!(len > 0, "empty concatenation");
        // SAFETY: chunks sum to len, initialized in order before returning.
        let mut out = unsafe { self.stream_alloc::<f32>(len)? };
        let mut start = 0;
        for &(buf, n) in chunks {
            let _event = self.measure("concat", None, n as u64 * 4)?;
            self.stream.memcpy_dtod(
                &buf.float()?.slice(..n),
                &mut out.slice_mut(start..start + n),
            )?;
            start += n;
        }
        Ok(self.track(Data::Float(out)))
    }
    fn run(&self, op: Op, args: &[&Self::Buf], len: usize) -> Result<Self::Buf> {
        use Op::*;
        for (index, b) in args.iter().enumerate() {
            self.check(b)?;
            if matches!(&b.data, Data::TextBf16(_)) {
                ensure!(
                    index == 1 && matches!(op, TextGemm { .. } | TextBiasGemm { .. }),
                    "BF16 source is only a text matrix"
                );
            }
        }
        let expanded;
        let mut operands;
        let args = if let Some(Data::TextBf16(raw)) = args.get(1).map(|a| &a.data) {
            let (TextGemm { n, k, .. } | TextBiasGemm { n, k, .. }) = op else {
                unreachable!()
            };
            ensure!(
                n.checked_mul(k) == Some(raw.len() / 2),
                "wrong BF16 text shape"
            );
            expanded = self.expand_text(raw)?;
            operands = args.to_vec();
            operands[1] = &expanded;
            operands.as_slice()
        } else {
            args
        };
        op.validate(&args.iter().map(|b| b.data.spec()).collect::<Vec<_>>(), len)?;
        // Measured split-K changes Q, K, V and output projection rounding
        // at these heights. Other dense shapes keep GemmEx and its cache.
        let op = match op {
            MixedGemm { m, n, k } if !matches!((m, n, k), (384 | 768 | 1536, 2048, 2048)) => {
                Gemm { m, n, k }
            }
            other => other,
        };
        if let MixedGemm { m, n, k } = op {
            let pack = || -> Result<_> {
                Ok(self.track(Data::Half(self.pack(args[0].float()?, (m * k) as u32)?)))
            };
            let a = if let Some(cache) = &args[0].projection
                && args[0].float()?.len() == m * k
            {
                if cache.get().is_none() {
                    let _ = cache.set(pack()?);
                }
                cache
                    .get()
                    .ok_or_else(|| anyhow::anyhow!("missing projection cache"))?
                    .clone()
            } else {
                pack()?
            };
            return self.run(HalfGemm { m, n, k }, &[&a, args[1]], len);
        }
        if let GemmGelu { m, n, k } = op {
            if !self.compact_mlp || !mlp::supported(m, n, k) {
                let y = self.run(Gemm { m, n, k }, args, len)?;
                return self.run(HalfGelu, &[&y], len);
            }
            let Data::Half(w) = &args[1].data else {
                bail!("expected half weights")
            };
            return self.gemm_gelu(args[0].float()?, w, [m, n, k]);
        }
        // SAFETY: Op::validate bounded every index to i32. Packed pairs have
        // even channel counts and naturally aligned CUDA allocations. Inputs
        // are kept alive on the only stream through launch. RAII frees each
        // allocation on that stream after its last use, including error paths.
        unsafe {
            match op {
                HalfGemm { m, n, k } => {
                    let (Data::Half(a), Data::Half(b)) = (&args[0].data, &args[1].data) else {
                        bail!("expected packed inputs")
                    };
                    let mut out = self.stream_alloc::<f32>(len)?;
                    if n == 2048
                        && ((k == 8192 && m >= 768) || (k == 2048 && matches!(m, 384 | 768 | 1536)))
                    {
                        let _event = self.measure(
                            if k == 8192 {
                                "cublaslt.mlp"
                            } else {
                                "cublaslt.projection"
                            },
                            Some(op),
                            0,
                        )?;
                        self.lt_projection(
                            &args[0].data,
                            &args[1].data,
                            None,
                            &mut out,
                            [m, n, k],
                        )?;
                    } else {
                        let _event = self.measure("cublas.gemm_ex", Some(op), 0)?;
                        self.gemm_packed(a, b, &mut out, m as i32, n as i32, k as i32)?;
                    }
                    return Ok(self.track(Data::Float(out)));
                }
                HalfGelu | HalfIm2Col { .. } => {
                    let mut out = self.stream_alloc::<f16>(len)?;
                    let (name, count) = if matches!(op, HalfGelu) {
                        ("packed_gelu", len)
                    } else {
                        ("packed_col", len / 2)
                    };
                    let fun = self.module.load_function(name)?;
                    let count = count as u32;
                    let mut launch = self.stream.launch_builder(&fun);
                    launch.arg(args[0].float()?).arg(&mut out).arg(&count);
                    let params;
                    if let HalfIm2Col {
                        h,
                        w,
                        c,
                        factor,
                        offset,
                    } = op
                    {
                        params = [h as i32, w as i32, c as i32, factor as i32, offset as i32];
                        for p in &params {
                            launch.arg(p);
                        }
                    }
                    let _event = self.measure(name, Some(op), 0)?;
                    launch.launch(LaunchConfig::for_num_elems(count))?;
                    return Ok(self.track(Data::Half(out)));
                }
                _ => {}
            }
        }
        let x = args[0].float()?;
        let input = |i| -> Result<&CudaSlice<f32>> { args.get(i).unwrap_or(&args[0]).float() };
        let s = &self.stream;
        // SAFETY: validate checked input counts, bounds, dtypes, dimensions and
        // signed index range. Every successful branch writes exactly len f32s.
        // No buffer crosses streams and no output aliases any operand.
        unsafe {
            let mut out = self.stream_alloc::<f32>(len)?;
            let scratch = match op {
                Gemm { m, k, .. }
                    if x.len() == m * k
                        && args[0].projection.as_ref().and_then(|p| p.get()).is_some() =>
                {
                    0
                }
                HalfAttention { q, k, dim: 128, .. }
                    if q == k && k.is_multiple_of(64) && !(k == 512 && self.sparse_tail) =>
                {
                    4 * len
                }
                Gemm { m, k, .. } => 2 * m * k,
                Ggml { m, n, k, .. } if m > 1 => 2 * (m + n) * k,
                Fp8 { m, n, k, .. } => 2 * (m + n) * k,
                Int8 { m, n, k, group } => 2 * (m + n) * k + if group != 0 { 4 * m * k } else { 0 },
                _ => 0,
            };
            self.temporary(4 * len + scratch);
            let warp_cfg = |rows: usize| LaunchConfig {
                grid_dim: (rows.div_ceil(4) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            match op {
                TextBiasGemm { m, n, k } => {
                    let _event = self.measure("cublaslt.sgemm_bias", Some(op), 0)?;
                    self.lt_projection(
                        &args[0].data,
                        &args[1].data,
                        Some(input(2)?),
                        &mut out,
                        [m, n, k],
                    )?;
                }
                TextGemm { m, n, k } => {
                    // SAFETY: validated packed row-major f32 arrays, interpreted
                    // as column-major transposes. Pointer guards and the BLAS
                    // handle share this stream, so drops follow the GEMM.
                    let (a, _a) = input(1)?.device_ptr(s);
                    let (b, _b) = x.device_ptr(s);
                    let (c, _c) = out.device_ptr_mut(s);
                    let _event = self.measure("cublas.sgemm_text", Some(op), 0)?;
                    cublas::result::sgemm(
                        *self.blas.handle(),
                        cublasOperation_t::CUBLAS_OP_T,
                        cublasOperation_t::CUBLAS_OP_N,
                        n as i32,
                        m as i32,
                        k as i32,
                        &1.0,
                        a as *const f32,
                        k as i32,
                        b as *const f32,
                        k as i32,
                        &0.0,
                        c as *mut f32,
                        n as i32,
                    )?;
                }
                HalfAdd { width } => {
                    let fun = self.module.load_function("half_add")?;
                    let _event = self.measure("half_add", Some(op), 0)?;
                    // SAFETY: validated f32 arrays of len, width, len on this
                    // device, nonzero divisor. The launch guards both indices.
                    // The engine stream orders reads, writes and deferred frees.
                    s.launch_builder(&fun)
                        .arg(x)
                        .arg(input(1)?)
                        .arg(&mut out)
                        .arg(&(len as u32))
                        .arg(&(width as u32))
                        .launch(LaunchConfig::for_num_elems(len as u32))?;
                }
                RoundF16 => {
                    let fun = self.module.load_function("round_half")?;
                    let _event = self.measure("round_half", Some(op), 0)?;
                    s.launch_builder(&fun)
                        .arg(x)
                        .arg(&mut out)
                        .arg(&(len as u32))
                        .launch(LaunchConfig::for_num_elems(len as u32))?;
                }
                HalfAttention {
                    batch,
                    q,
                    k,
                    heads,
                    dim,
                } => {
                    ensure!(
                        self.capabilities().half_attention,
                        "FP16 attention requires SM80+"
                    );
                    // D is 64 or 128, so every two-channel load is aligned.
                    // One warp writes up to 16 rows with both edges predicated.
                    let mut cfg = warp_cfg(q.div_ceil(16) * heads);
                    cfg.grid_dim.2 = batch as u32;
                    if k == 512 && self.sparse_tail {
                        // SAFETY: one aligned float4 per lane scans a contiguous
                        // suffix of each validated K,V batch. Extents are separate
                        // aligned i32 slots and live through both stream launches.
                        let stride = heads * dim;
                        let mut extent = s.alloc_zeros::<i32>(batch)?;
                        let scan = self.module.load_function("mixed_tail")?;
                        let mut grid = LaunchConfig::for_num_elems((480 * stride / 4) as u32);
                        grid.grid_dim.2 = batch as u32;
                        let event = self.measure("mixed_tail", Some(op), 0)?;
                        s.launch_builder(&scan)
                            .arg(input(1)?)
                            .arg(input(2)?)
                            .arg(&mut extent)
                            .arg(&(stride as i32))
                            .launch(grid)?;
                        drop(event);
                        let fun = self.module.load_function(&format!("mixed_padded{dim}"))?;
                        let _event = self.measure("mixed_padded", Some(op), 0)?;
                        s.launch_builder(&fun)
                            .arg(x)
                            .arg(input(1)?)
                            .arg(input(2)?)
                            .arg(&mut out)
                            .arg(&(q as i32))
                            .arg(&(heads as i32))
                            .arg(&extent)
                            .launch(cfg)?;
                        return Ok(self.track(Data::Float(out)));
                    }
                    if dim == 128 && q == k && k.is_multiple_of(64) {
                        // SAFETY: validation bounds batch*q*heads*128 by i32.
                        // Each 128-thread block reads eight complete aligned rows
                        // and initializes exactly 512 disjoint u32 pairs in each
                        // scratch slice. Stream-ordered ownership retains them
                        // through the MMA kernel and frees them on all exits.
                        let mut kt = self.stream_alloc::<u32>(len / 2)?;
                        let mut vt = self.stream_alloc::<u32>(len / 2)?;
                        let pack = self.module.load_function("tile_kv128")?;
                        let event = self.measure("tile_kv128", Some(op), 0)?;
                        s.launch_builder(&pack)
                            .arg(input(1)?)
                            .arg(input(2)?)
                            .arg(&mut kt)
                            .arg(&mut vt)
                            .arg(&(k as i32))
                            .arg(&(heads as i32))
                            .launch(LaunchConfig {
                                grid_dim: ((len / 1024) as u32, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                        drop(event);
                        let fun = self.module.load_function("mixed_tiled128")?;
                        let _event = self.measure("mixed_tiled128", Some(op), 0)?;
                        s.launch_builder(&fun)
                            .arg(x)
                            .arg(&kt)
                            .arg(&vt)
                            .arg(&mut out)
                            .arg(&(q as i32))
                            .arg(&(k as i32))
                            .arg(&(heads as i32))
                            .launch(cfg)?;
                        return Ok(self.track(Data::Float(out)));
                    }
                    let fun = self.module.load_function(&format!("mixed{dim}"))?;
                    let _event =
                        self.measure(if dim == 64 { "mixed64" } else { "mixed128" }, Some(op), 0)?;
                    s.launch_builder(&fun)
                        .arg(x)
                        .arg(input(1)?)
                        .arg(input(2)?)
                        .arg(&mut out)
                        .arg(&(q as i32))
                        .arg(&(k as i32))
                        .arg(&(heads as i32))
                        .launch(cfg)?;
                }
                Gemm { m, n, k } => {
                    let Data::Half(w) = &args[1].data else {
                        bail!("expected half weights")
                    };
                    if let Some(cache) = &args[0].projection
                        && x.len() == m * k
                    {
                        if cache.get().is_none() {
                            let buf = self.track(Data::Half(self.pack(x, (m * k) as u32)?));
                            let _ = cache.set(buf);
                        }
                        let Some(Data::Half(data)) = cache.get().map(|v| &v.data) else {
                            bail!("invalid cached projection");
                        };
                        let _event = self.measure("cublas.gemm_ex", Some(op), 0)?;
                        self.gemm_packed(data, w, &mut out, m as i32, n as i32, k as i32)?;
                    } else {
                        self.gemm(x, w, &mut out, op)?;
                    }
                }
                Ggml { .. } => {
                    let Data::Half(w) = &args[1].data else {
                        bail!("expected packed GGML weights")
                    };
                    self.ggml(x, w, &mut out, op)?;
                }
                Fp8 { n, k, e5m2, .. } => {
                    let Data::Half(w) = &args[1].data else {
                        bail!("expected packed FP8")
                    };
                    let mut tmp = self.stream_alloc::<f16>(n * k)?;
                    let fun = self.module.load_function("dequant_fp8")?;
                    let unpack = self.measure("dequant_fp8", Some(op), 0)?;
                    s.launch_builder(&fun)
                        .arg(w)
                        .arg(input(2)?)
                        .arg(&mut tmp)
                        .arg(&((n * k) as u32))
                        .arg(&(k as u32))
                        .arg(&(e5m2 as u32))
                        .launch(LaunchConfig::for_num_elems((n * k) as u32))?;
                    drop(unpack);
                    self.gemm(x, &tmp, &mut out, op)?;
                }
                Int8 { m, n, k, group } => {
                    let Data::Half(w) = &args[1].data else {
                        bail!("expected packed int8")
                    };
                    let mut tmp = self.stream_alloc::<f16>(n * k)?;
                    let fun = self.module.load_function("dequant_i8")?;
                    let unpack = self.measure("dequant_i8", Some(op), 0)?;
                    s.launch_builder(&fun)
                        .arg(w)
                        .arg(input(2)?)
                        .arg(&mut tmp)
                        .arg(&((n * k) as u32))
                        .arg(&(k as u32))
                        .launch(LaunchConfig::for_num_elems((n * k) as u32))?;
                    drop(unpack);
                    let mut rot;
                    let src = if group == 256 {
                        rot = self.stream_alloc::<f32>(m * k)?;
                        let fun = self.module.load_function("convrot")?;
                        let _event = self.measure("convrot", Some(op), 0)?;
                        s.launch_builder(&fun)
                            .arg(x)
                            .arg(&mut rot)
                            .launch(LaunchConfig {
                                grid_dim: ((m * k / 256) as u32, 1, 1),
                                block_dim: (64, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                        &rot
                    } else {
                        x
                    };
                    self.gemm(src, &tmp, &mut out, op)?;
                }
                Attention {
                    q,
                    k,
                    heads,
                    kv,
                    dim,
                    causal,
                }
                | TextAttention {
                    q,
                    k,
                    heads,
                    kv,
                    dim,
                    causal,
                } => {
                    ensure!(
                        matches!(dim, 64 | 128 | 384),
                        "unsupported attention head dimension {dim}"
                    );
                    // Forge expands masked GQA into efficient SDPA starting at
                    // 128K query elements. Below it Torch uses math SDPA.
                    if matches!(op, TextAttention { .. })
                        && causal
                        && dim == 128
                        && heads > kv
                        && len >= 131_072
                        && self.compensated
                        && self.sliced
                    {
                        // SAFETY: validation guarantees q == k, kv > 0, heads
                        // divisible by kv. Every warp writes at most 16 rows
                        // of a single Q head and reads one shared K/V head.
                        let f = self.module.load_function("sdpa_causal128")?;
                        let _event = self.measure("sdpa_causal128", Some(op), 0)?;
                        s.launch_builder(&f)
                            .arg(x)
                            .arg(input(1)?)
                            .arg(input(2)?)
                            .arg(&mut out)
                            .arg(&(q as i32))
                            .arg(&(heads as i32))
                            .arg(&(kv as i32))
                            .launch(warp_cfg(q.div_ceil(16) * heads))?;
                        return Ok(self.track(Data::Float(out)));
                    }
                    // SAFETY: one warp owns 16 consecutive query rows of a
                    // single head. Both matrix edges are predicated in sdpa.cu.
                    if self.compensated
                        && !causal
                        && heads == kv
                        && matches!(dim, 64 | 128)
                        && self.sliced
                    {
                        if self.sparse_tail && k == 512 && dim == 128 {
                            let stride = heads * dim;
                            // SAFETY: K and V each have 512*stride elements.
                            // A multiple of 128 ensures every float4 read
                            // is aligned and warps cannot straddle rows.
                            let mut extent = s.alloc_zeros::<i32>(1)?;
                            let scan = self.module.load_function("kv_tail")?;
                            let tail = self.measure("kv_tail", Some(op), 0)?;
                            s.launch_builder(&scan)
                                .arg(input(1)?)
                                .arg(input(2)?)
                                .arg(&mut extent)
                                .arg(&(stride as i32))
                                .launch(LaunchConfig::for_num_elems((480 * stride / 4) as u32))?;
                            drop(tail);
                            let f = self.module.load_function("sdpa_padded")?;
                            let _event = self.measure("sdpa_padded", Some(op), 0)?;
                            s.launch_builder(&f)
                                .arg(x)
                                .arg(input(1)?)
                                .arg(input(2)?)
                                .arg(&mut out)
                                .arg(&(q as i32))
                                .arg(&(heads as i32))
                                .arg(&extent)
                                .launch(warp_cfg(q.div_ceil(16) * heads))?;
                            return Ok(self.track(Data::Float(out)));
                        }
                        let fun = self.module.load_function(&format!("sdpa{dim}"))?;
                        let _event = self.measure(
                            if dim == 64 { "sdpa64" } else { "sdpa128" },
                            Some(op),
                            0,
                        )?;
                        s.launch_builder(&fun)
                            .arg(x)
                            .arg(input(1)?)
                            .arg(input(2)?)
                            .arg(&mut out)
                            .arg(&(q as i32))
                            .arg(&(k as i32))
                            .arg(&(heads as i32))
                            .launch(warp_cfg(q.div_ceil(16) * heads))?;
                        return Ok(self.track(Data::Float(out)));
                    }
                    if !causal
                        && heads == kv
                        && q >= 512
                        && k >= 256
                        && heads * k < 16 * 1024 * 1024
                        && self.sliced
                    {
                        self.sliced_attention(x, input(1)?, input(2)?, &mut out, op)?;
                        return Ok(self.track(Data::Float(out)));
                    }
                    let name = if causal && k <= 32 && dim == 128 {
                        "causal_short"
                    } else if causal && q == k && k <= 1024 && dim == 128 {
                        "causal_warp"
                    } else {
                        match dim {
                            64 => "attn64",
                            128 => "attn128",
                            _ => "attn384",
                        }
                    };
                    let fun = self.module.load_function(name)?;
                    let _event = self.measure(name, Some(op), 0)?;
                    s.launch_builder(&fun)
                        .arg(x)
                        .arg(input(1)?)
                        .arg(input(2)?)
                        .arg(&mut out)
                        .arg(&((q * heads) as i32))
                        .arg(&(k as i32))
                        .arg(&(heads as i32))
                        .arg(&(kv as i32))
                        .arg(&(causal as i32))
                        .launch(warp_cfg(q * heads))?;
                }
                RmsRope { heads, dim } | HalfRmsRope { heads, dim } => {
                    let f = self.module.load_function("image_rotate")?;
                    let _event = self.measure("image_rotate", Some(op), 0)?;
                    s.launch_builder(&f)
                        .arg(x)
                        .arg(input(1)?)
                        .arg(input(2)?)
                        .arg(&mut out)
                        .arg(&((len / dim) as i32))
                        .arg(&(heads as i32))
                        .arg(&i32::from(matches!(op, HalfRmsRope { .. })))
                        .launch(warp_cfg(len / dim))?;
                }
                Rms { width, .. } | Ada { width } | HalfAda { width, .. } => {
                    let fast = match op {
                        Rms { .. } => matches!(width, 64 | 128 | 1024 | 2048 | 4096),
                        _ => width == 2048,
                    };
                    let name = if fast { "vector_norm" } else { "row_norm" };
                    let fun = self.module.load_function(name)?;
                    let _event = self.measure(name, Some(op), 0)?;
                    let (eps, ada) = match op {
                        Rms { eps, .. } => (eps, 0i32),
                        HalfAda { final_layer, .. } => (1e-6, 2 + i32::from(final_layer)),
                        _ => (1e-6, 1),
                    };
                    s.launch_builder(&fun)
                        .arg(x)
                        .arg(input(1)?)
                        .arg(&mut out)
                        .arg(&((len / width) as i32))
                        .arg(&(width as i32))
                        .arg(&eps)
                        .arg(&ada)
                        .launch(if fast && width > 128 {
                            LaunchConfig {
                                grid_dim: ((len / width) as u32, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            }
                        } else {
                            warp_cfg(len / width)
                        })?;
                }
                _ => {
                    let (id, a, b, c, d, e, f) = match op {
                        Add { width, alpha } => (0i32, width, 0, 0, 0, 0, alpha),
                        Gate { width } => (1, width, 0, 0, 0, 0, 0.),
                        Silu => (2, 0, 0, 0, 0, 0, 0.),
                        Swiglu => (3, 0, 0, 0, 0, 0, 0.),
                        Gelu => (4, 0, 0, 0, 0, 0, 0.),
                        TextRope { heads, dim } => (5, heads, dim, 1, 0, 0, 0.),
                        Rope { heads, dim } => (5, heads, dim, 0, 0, 0, 0.),
                        Im2Col {
                            h,
                            w,
                            c,
                            factor,
                            offset,
                        } => (6, h, w, c, factor, offset, 0.),
                        Slice {
                            stride,
                            start,
                            width,
                        } => (7, stride, start, width, 0, 0, 0.),
                        _ => unreachable!(),
                    };
                    let fun = self.module.load_function("point")?;
                    let _event = self.measure("point", Some(op), 0)?;
                    s.launch_builder(&fun)
                        .arg(x)
                        .arg(input(1)?)
                        .arg(input(2)?)
                        .arg(&mut out)
                        .arg(&(len as u32))
                        .arg(&id)
                        .arg(&(a as i32))
                        .arg(&(b as i32))
                        .arg(&(c as i32))
                        .arg(&(d as i32))
                        .arg(&(e as i32))
                        .arg(&f)
                        .launch(LaunchConfig::for_num_elems(len as u32))?;
                }
            }
            Ok(self.track_output(
                Data::Float(out),
                self.reuse_projection
                    && matches!(op, Ada { width: 2048 } | HalfAda { width: 2048, .. }),
            ))
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA"]
    fn scaled_fp8() -> Result<()> {
        let gpu = Cuda::new(0)?;
        // Identity input isolates each finite FP8 value after rescaling and rounding.
        let x = gpu.upload(&[1., 0., 0., 1.])?;
        for e5m2 in [false, true] {
            let (bits, bias, limit) = if e5m2 { (2, 15, 124) } else { (3, 7, 127) };
            let w = gpu.weight(
                &(0..limit)
                    .map(|i| f16::from_le_bytes([i, i | 128]))
                    .collect::<Vec<_>>(),
            )?;
            let scales = (0..limit)
                .map(|i| 0.25 + i as f32 / 256.)
                .collect::<Vec<_>>();
            let s = gpu.upload(&scales)?;
            let n = scales.len();
            let result = gpu.run(
                Op::Fp8 {
                    m: 2,
                    n,
                    k: 2,
                    e5m2,
                },
                &[&x, &w, &s],
                n * 2,
            )?;
            let results = gpu.read(&result, n * 2)?;
            for (i, scale) in scales.iter().enumerate() {
                let e = (i >> bits) as i32;
                let m = (i % (1 << bits)) as f32 / (1 << bits) as f32;
                let v = (m + f32::from(e != 0)) * 2f32.powi(e.max(1) - bias);
                let expected = f16::from_f32(v * scale).to_f32();
                assert_eq!(results[i], expected, "e5m2={e5m2} code={i}");
                assert_eq!(results[n + i], -expected);
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA"]
    fn reused_pinned_uploads() -> Result<()> {
        let cuda = Cuda::new(0)?;
        let mut matrices = Vec::new();
        // All copies use the same staging slot. Changing the host source after
        // each upload must not change another matrix still queued for DMA.
        for step in 1..=12 {
            let raw = half::bf16::from_f32(step as f32)
                .to_le_bytes()
                .repeat(1024 * 1024);
            matrices.push(cuda.upload_bf16(&raw)?.unwrap());
        }
        let x = cuda.upload(&vec![1.; 1024])?;
        for (i, w) in matrices.iter().enumerate() {
            let y = cuda.run(
                Op::Gemm {
                    m: 1,
                    n: 1024,
                    k: 1024,
                },
                &[&x, w],
                1024,
            )?;
            ensure!(
                cuda.read(&y, 1024)?
                    .iter()
                    .all(|&v| v == ((i + 1) * 1024) as f32),
                "staging overwritten before matrix {i} finished uploading"
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA"]
    fn causal_gqa_edges() -> Result<()> {
        let gpu = Cuda::new(0)?;
        for count in [32, 33, 687, 1024, 1025] {
            let len = count * 4 * 128;
            let q = gpu.upload(&vec![0.; len])?;
            let k = gpu.upload(&vec![0.; len / 2])?;
            // Uniform causal attention returns the mean of each prefix.
            // Differing value heads detect incorrect GQA broadcast.
            let v = gpu.upload(
                &(0..len / 2)
                    .map(|i| (i / 256 + 100 * (i / 128 % 2)) as f32)
                    .collect::<Vec<_>>(),
            )?;
            let y = gpu.run(
                Op::Attention {
                    q: count,
                    k: count,
                    heads: 4,
                    kv: 2,
                    dim: 128,
                    causal: true,
                },
                &[&q, &k, &v],
                len,
            )?;
            for (i, head) in gpu.read(&y, len)?.as_chunks::<128>().0.iter().enumerate() {
                let n = i / 4 + 1;
                let offset = (i / 2 % 2) * 100;
                // Match the operation order, including FP32 rounding on
                // every weighted value. Online attention normalizes last.
                let expected = if count <= 1024 {
                    let weight = f64::from(1.0 / n as f32);
                    (0..n).fold(0., |sum, j| {
                        (weight * (offset + j) as f64 + f64::from(sum)) as f32
                    })
                } else {
                    offset as f32 + (n - 1) as f32 * 0.5
                };
                for &x in head {
                    assert_eq!(x, expected, "{count} tokens, row {i}");
                }
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA"]
    fn gpu() -> Result<()> {
        let gpu = Cuda::new(0)?;
        // CUDA Forge reference for the first two Normal intervals. In the
        // second interval host logf differs by one ULP on Windows.
        let grid = [1., f32::from_bits(0x3f729225), f32::from_bits(0x3f61fe60)];
        let coeff = gpu.dpm_coefficients(&grid)?.unwrap();
        assert_eq!(coeff[1], [0.9316603, 0.06833971, 0.65685254]);
        assert!(gpu.dpm_coefficients(&[1., 0.]).is_err());
        let x = gpu.upload(&[1.; 512])?;
        let weights = gpu.upload(&[2.; 128])?;
        let trig = gpu.spatial_angles(&[0.; 128])?;
        let y = gpu.run(
            Op::RmsRope { heads: 2, dim: 128 },
            &[&x, &weights, &trig],
            512,
        )?;
        assert!(gpu.read(&y, 512)?.iter().all(|v| (v - 2.).abs() < 2e-6));
        let x = gpu.upload(&[2., 1., 3., 4.])?;
        let w = gpu.weight(&[f16::ONE, f16::ZERO, f16::ONE, f16::ONE])?;
        let y = gpu.run(Op::Gemm { m: 2, n: 2, k: 2 }, &[&x, &w], 4)?;
        assert_eq!(gpu.read(&y, 4)?, [2., 3., 3., 7.]);
        let z = gpu.run(
            Op::Add {
                width: 4,
                alpha: -1.,
            },
            &[&y, &x],
            4,
        )?;
        assert_eq!(gpu.read(&z, 4)?, [0., 2., 0., 3.]);
        let z = gpu.upload(&[0.; 128])?;
        let v = gpu.upload(&[vec![1.; 64], vec![3.; 64]].concat())?;
        let a = gpu.run(
            Op::Attention {
                q: 2,
                k: 2,
                heads: 1,
                kv: 1,
                dim: 64,
                causal: true,
            },
            &[&z, &z, &v],
            128,
        )?;
        assert_eq!(gpu.read(&a, 128)?, [vec![1.; 64], vec![2.; 64]].concat());
        Ok(())
    }
}
