use crate::{Buf, Vulkan, memory::Kind};
use anima_tensor::{Backend, Op};
use anyhow::{Context, Result, ensure};
use half::f16;

fn grid(count: usize) -> [u32; 3] {
    let width = count.min(65535);
    [width as u32, count.div_ceil(width) as u32, 1]
}

impl Backend for Vulkan {
    type Buf = Buf;

    fn upload(&self, data: &[f32]) -> Result<Buf> {
        self.stage(bytemuck::cast_slice(data), data.len(), Kind::Float)
    }

    fn weight(&self, data: &[f16]) -> Result<Buf> {
        self.stage(bytemuck::cast_slice(data), data.len(), Kind::Half)
    }

    fn read(&self, buf: &Buf, len: usize) -> Result<Vec<f32>> {
        self.download(buf, len)
    }

    fn concat(&self, chunks: &[(&Buf, usize)]) -> Result<Buf> {
        let mut total = 0usize;
        for &(buf, len) in chunks {
            self.check(buf)?;
            ensure!(
                buf.0.kind == Kind::Float && len > 0 && len <= buf.0.len,
                "invalid Vulkan concatenation range or type"
            );
            total = total
                .checked_add(len)
                .context("concatenation size overflow")?;
        }
        let out = self.pool.get(&self.device, total, Kind::Float)?;
        let mut offset = 0;
        let mut queue = self.queue.borrow_mut();
        for &(buf, len) in chunks {
            let bytes = len as u64 * 4;
            queue.copy(&buf.0.data, &out.0.data, offset, bytes, false)?;
            offset += bytes;
        }
        Ok(out)
    }

    fn sync(&self) -> Result<()> {
        self.queue.borrow_mut().flush()
    }

    fn trim(&self) -> Result<()> {
        self.sync()?;
        self.pool.trim();
        Ok(())
    }

    fn memory(&self) -> (u64, u64) {
        (self.device.current.get(), self.device.peak.get())
    }

    fn available_bytes(&self) -> Option<u64> {
        self.device.available()
    }

    fn run(&self, op: Op, args: &[&Buf], len: usize) -> Result<Buf> {
        use Op::*;
        let mut inputs = Vec::with_capacity(args.len());
        for buf in args {
            self.check(buf)?;
            inputs.push((buf.0.len, buf.0.kind == Kind::Half));
        }
        op.validate(&inputs, len)?;
        let out = self.pool.get(&self.device, len, Kind::Float)?;
        let mut buffers = vec![&out.0.data];
        buffers.extend(args.iter().map(|b| &b.0.data));
        macro_rules! launch {
            ($name:literal, $push:expr, $grid:expr) => {
                self.queue.borrow_mut().dispatch(
                    $name,
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")),
                    &buffers,
                    &$push,
                    $grid,
                )?
            };
        }
        match op {
            Gemm { m, n, k }
            | Int8 { m, n, k, .. }
            | Fp8 { m, n, k, .. }
            | Ggml { m, n, k, .. } => {
                let rotated;
                if matches!(op, Int8 { group: 256, .. }) {
                    rotated = self.pool.get(&self.device, m * k, Kind::Float)?;
                    let groups = m * k / 256;
                    self.queue.borrow_mut().dispatch(
                        "convrot",
                        include_bytes!(concat!(env!("OUT_DIR"), "/convrot.spv")),
                        &[&rotated.0.data, &args[0].0.data],
                        &[groups as u32, 0, 0, 0, 0, 0, 0, 0],
                        grid(groups),
                    )?;
                    buffers[1] = &rotated.0.data;
                }
                let format_id = match op {
                    Ggml { ty, .. } => ty,
                    Int8 { .. } => 1,
                    Fp8 { e5m2, .. } => 256 + u32::from(e5m2),
                    _ => 0,
                };
                let params = [m as u32, n as u32, k as u32, format_id, 0, 0, 0, 0];
                let tiles = [n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1];
                if self.cooperative_matrix()
                    && format_id == 0
                    && (m | n).is_multiple_of(64)
                    && k.is_multiple_of(32)
                {
                    launch!("cooperative", params, tiles);
                } else {
                    launch!("gemm", params, tiles);
                }
            }
            Rms { width, .. } | Ada { width } => {
                let (ada, eps) = if let Rms { eps, .. } = op {
                    (0, eps)
                } else {
                    (1, 1e-6)
                };
                let rows = len / width;
                let params = [rows as u32, width as u32, ada, eps.to_bits(), 0, 0, 0, 0];
                // Welford merges require equal-sized partials for AdaLN.
                // RMSNorm is just a sum of squares, so vector tails may be empty.
                if self.device.vector_norm && width.is_multiple_of(if ada == 0 { 4 } else { 512 }) {
                    let groups = if width <= 128 { rows.div_ceil(4) } else { rows };
                    launch!("norm_vector", params, grid(groups));
                } else {
                    launch!("norm", params, grid(rows));
                }
            }
            Attention {
                q,
                k,
                heads,
                kv,
                dim,
                causal,
            } => {
                ensure!(
                    dim <= 384,
                    "Vulkan attention supports head dimensions up to 384"
                );
                let rows = q * heads;
                let params = [
                    rows as u32,
                    k as u32,
                    heads as u32,
                    kv as u32,
                    dim as u32,
                    causal as u32,
                    0,
                    0,
                ];
                let subgroups = grid(rows.div_ceil(4));
                match (self.device.subgroup32, dim) {
                    (true, 128)
                        if !causal
                            && self.device.cooperative
                            && q.is_multiple_of(4)
                            && k.is_multiple_of(2) =>
                    {
                        launch!("attention_tile", params, grid(rows.div_ceil(16)))
                    }
                    (true, 64) => launch!("attn64", params, subgroups),
                    (true, 128) => launch!("attn128", params, subgroups),
                    (true, 384) if self.device.wide_subgroup32 => {
                        launch!("attn384", params, subgroups)
                    }
                    _ => launch!("attention", params, grid(rows)),
                }
            }
            _ => {
                let (id, a, b, c, d, e, alpha) = match op {
                    Add { width, alpha } => (0, width, 0, 0, 0, 0, alpha),
                    Gate { width } => (1, width, 0, 0, 0, 0, 0.),
                    Silu => (2, 0, 0, 0, 0, 0, 0.),
                    Swiglu => (3, 0, 0, 0, 0, 0, 0.),
                    Gelu => (4, 0, 0, 0, 0, 0, 0.),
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
                    Gemm { .. }
                    | Int8 { .. }
                    | Fp8 { .. }
                    | Ggml { .. }
                    | Rms { .. }
                    | Ada { .. }
                    | Attention { .. } => {
                        unreachable!()
                    }
                };
                let params = [
                    len as u32,
                    id,
                    a as u32,
                    b as u32,
                    c as u32,
                    d as u32,
                    e as u32,
                    alpha.to_bits(),
                ];
                launch!("point", params, grid(len.div_ceil(256)));
            }
        }
        Ok(out)
    }
}
