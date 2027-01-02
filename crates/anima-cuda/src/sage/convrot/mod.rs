//! SM89 ConvRot256 projections. The fixed-input example calls the same
//! kernels as the explicit 40-block pipeline, without feeding back any data.
mod int_mm;
mod ptx;
use super::profile::Capture;
use anima_loader::Weights;
use anyhow::{Context, Result, ensure};
use cudarc::{driver::*, nvrtc::Ptx};
use std::{collections::HashMap, sync::Arc};

pub fn source() -> String {
    ptx::source() + &ptx::scale_kernels()
}
fn grid(x: usize, y: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

pub struct Kernel {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    rotate: CudaFunction,
    two: CudaFunction,
    lt: int_mm::Integer,
}
type Dot = (CudaSlice<u8>, CudaSlice<f32>, CudaSlice<i32>);
impl Kernel {
    pub fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        ensure!(stream.context().compute_capability()? == (8, 9));
        let module = stream.context().load_module(Ptx::from_src(source()))?;
        Ok(Self {
            stream: stream.clone(),
            rotate: module.load_function("rotate")?,
            two: module.load_function("two_rows")?,
            module,
            lt: int_mm::Integer::new(stream)?,
        })
    }
    pub fn dot(
        &mut self,
        x: &CudaSlice<u16>,
        weights: &CudaSlice<u8>,
        [m, n, k]: [usize; 3],
    ) -> Result<Dot> {
        let stream = &self.stream;
        ensure!(
            matches!(
                (m, n, k),
                (2, 256, 2048)
                    | (2, 6144, 256)
                    | (2048, 2048 | 6144 | 8192, 2048)
                    | (1024, 2048, 1024)
                    | (2048, 2048, 8192)
            ) && Arc::ptr_eq(stream, x.stream())
                && Arc::ptr_eq(stream, weights.stream())
                && x.len() == m * k
                && weights.len() == n * k,
            "invalid W8A8 input"
        );
        let mut q = stream.alloc_zeros::<u8>(m * k)?;
        let mut xs = stream.alloc_zeros::<f32>(m)?;
        let mut dots = stream.alloc_zeros::<i32>(m * n)?;

        let width = k as u32;
        let rotate = &self.rotate;
        // SAFETY: one 256-thread CTA per row. K is a positive multiple
        // of 256 up to 8192. Four radix-four passes address disjoint
        // quartets per pass, with block barriers. m*k fits u32. Driver
        // allocations have scalar alignment, no aliases, and stay on the
        // same stream through all launches, copies and ordered releases.
        unsafe {
            stream
                .launch_builder(rotate)
                .arg(x)
                .arg(&mut q)
                .arg(&mut xs)
                .arg(&width)
                .launch(grid(m, 1, 256))?;
        }
        if m == 2 {
            let dot = &self.two;
            // SAFETY: one warp per dot. K is divisible by 128; both
            // matrices are four-byte aligned and every packed read stays
            // in its row. Each warp writes one unique i32 bounded by
            // K*128*128. Same live stream and guarded releases as above.
            unsafe {
                stream
                    .launch_builder(dot)
                    .arg(&q)
                    .arg(weights)
                    .arg(&mut dots)
                    .arg(&width)
                    .launch(grid(n, 2, 32))?;
            }
        } else {
            self.lt.product(&q, weights, &mut dots, [m, n, k])?;
        }
        Ok((q, xs, dots))
    }
    pub fn dequant(
        &self,
        dots: &CudaSlice<i32>,
        xs: &CudaSlice<f32>,
        ws: &CudaSlice<f32>,
        order: &str,
    ) -> Result<CudaSlice<u16>> {
        let stream = &self.stream;
        let (m, n) = (xs.len(), ws.len());
        ensure!(
            matches!(order, "xw" | "wx" | "scales")
                && matches!(m, 2 | 1024 | 2048)
                && matches!(n, 256 | 2048 | 6144 | 8192)
                && dots.len() == m * n
                && [dots.stream(), xs.stream(), ws.stream()]
                    .iter()
                    .all(|s| Arc::ptr_eq(s, stream))
        );
        let mut out = stream.alloc_zeros::<u16>(m * n)?;
        let dequant = self.module.load_function(&format!("scale_{order}"))?;
        // SAFETY: N%256=0. Exactly m*n distinct BF16 outputs, with
        // row/column scale indices <m and <n. Inputs are immutable,
        // naturally aligned driver allocations. All transfers and
        // releases are ordered after this launch on the owning stream.
        unsafe {
            stream
                .launch_builder(&dequant)
                .arg(dots)
                .arg(xs)
                .arg(ws)
                .arg(&mut out)
                .arg(&(n as u32))
                .launch(grid(n / 256, m, 256))?;
        }
        Ok(out)
    }
}
struct Matrix {
    bytes: CudaSlice<u8>,
    scales: CudaSlice<f32>,
}
pub(super) struct Projections {
    kernel: Kernel,
    cache: HashMap<String, Matrix>,
}
impl Projections {
    pub(super) fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            kernel: Kernel::new(stream)?,
            cache: HashMap::new(),
        })
    }
    pub(super) fn bytes(&self) -> usize {
        self.cache
            .values()
            .map(|w| w.bytes.len() + 4 * w.scales.len())
            .sum()
    }
    pub(super) fn project(
        &mut self,
        model: &Weights,
        trace: &Capture,
        key: &str,
        x: &CudaSlice<u16>,
        n: usize,
        k: usize,
    ) -> Result<CudaSlice<u16>> {
        let m = x.len().checked_div(k).context("invalid W8A8 K")?;
        ensure!(
            n.checked_mul(k).is_some()
                && matches!(n, 256 | 2048 | 6144 | 8192)
                && matches!(k, 256 | 1024 | 2048 | 8192)
        );
        let stream = self.kernel.stream.clone();
        if !self.cache.contains_key(key) {
            let mut data = Vec::with_capacity(n * k);
            let mut scales = Vec::with_capacity(n);
            let mut append = |name: &str, rows: usize| -> Result<()> {
                ensure!(model.shape(name) == Some([rows, k].as_slice()));
                let w = model.int8(name)?.context("expected ConvRot256")?;
                ensure!(w.group == 256 && w.data.len() == rows * k && w.scales.len() == rows);
                data.extend_from_slice(w.data);
                scales.extend_from_slice(&w.scales);
                Ok(())
            };
            if let Some(prefix) = key.strip_suffix(".qkv") {
                ensure!((m, n, k) == (2048, 6144, 2048));
                for p in ["q", "k", "v"] {
                    append(&format!("{prefix}.{p}_proj.weight"), 2048)?;
                }
            } else {
                append(key, n)?;
            }
            let matrix = Matrix {
                bytes: trace.upload(&stream, "sage.int8.weight", &data)?,
                scales: trace.upload(&stream, "sage.int8.scales", &scales)?,
            };
            self.cache.insert(key.to_owned(), matrix);
        }
        let w = &self.cache[key];
        let _event = trace.begin(&stream, "sage.convrot256")?;
        let (_q, xs, dots) = self.kernel.dot(x, &w.bytes, [m, n, k])?;
        self.kernel.dequant(&dots, &xs, &w.scales, "xw")
    }
}
