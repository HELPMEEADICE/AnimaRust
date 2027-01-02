//! Single-frame Wan decoder. Packed BF16 parameters belong to one
//! model and stream. Activations and decoded pixels are local to each call.
pub(super) mod probe;
use super::{
    config,
    lt::{Dtype, Session},
    profile::Capture,
};
use anima_loader::Weights;
use anyhow::{Context, Result, ensure};
use cudarc::driver::*;
use half::bf16;
use serde_json::{Map, Value, json};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::Write,
    path::PathBuf,
    rc::Rc,
    sync::Arc,
};

fn tile_lanes(words: usize, width: usize) -> usize {
    if cfg!(feature = "experimental-vae-tiles")
        && words.is_multiple_of(256 * 8)
        && width.is_multiple_of(8)
    {
        8
    } else {
        1
    }
}

const MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
const STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.916,
];
const TILE: usize = 8192;
type Buf = CudaSlice<u16>;

/// Constructed only for the supported pixel grids below and their three
/// powers-of-two upsampling stages. All indices, including RGB and BF16
/// convolution offsets, fit i32. Each stage covers complete 64-pixel groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grid {
    width: usize,
    height: usize,
}

impl Grid {
    fn latent(width: usize, height: usize) -> Result<Self> {
        ensure!(
            anima_tensor::supported_sage_size(width, height),
            "unsupported Wan output {width}x{height}"
        );
        Ok(Self {
            width: width / 8,
            height: height / 8,
        })
    }

    fn pixels(self) -> usize {
        self.width * self.height
    }

    fn upsample(self) -> Result<Self> {
        ensure!(
            self.width <= 608 && self.height <= 608 && self.pixels() <= 512 * 512,
            "invalid Wan upsample size"
        );
        Ok(Self {
            width: self.width * 2,
            height: self.height * 2,
        })
    }

    // Return (primary order, first output pixel using C32). In the
    // rectangular half-resolution stage Forge splits each 192-channel
    // residual into three strips. The last strip uses another cuDNN order.
    // Only the row ownership changes. im2col always sees the whole image.
    fn order(self, prefix: &str, r: usize, c: usize, n: usize, up: bool) -> (usize, usize) {
        if !up && r == 3 && c == n {
            if matches!((self.width, self.height), (208, 304) | (304, 208))
                && c == 384
                && (prefix.starts_with("decoder.upsamples.5.residual.")
                    || prefix.starts_with("decoder.upsamples.6.residual."))
            {
                return (64, self.pixels());
            }
            if matches!((self.width, self.height), (416, 608) | (608, 416)) && c == 192 {
                return (64, 2 * self.height.div_ceil(3) * self.width);
            }
        }
        (
            self.stripe(r, c, n, up),
            self.pixels() * if up { 4 } else { 1 },
        )
    }

    // Two adjacent 3x3 convolutions need one intermediate row from
    // across each cut, in the order used on *that* side of the cut.
    fn intermediate(self) -> Self {
        if matches!((self.width, self.height), (416, 608) | (608, 416)) {
            Self {
                height: self.height + 2,
                ..self
            }
        } else {
            self
        }
    }

    fn stripe(self, r: usize, c: usize, n: usize, up: bool) -> usize {
        // Observed SM89 cuDNN channel traversal. The 64² and 96²
        // residual blocks use C64, while the 128² block uses C32.
        // The cache checks this order before reusing any packed weight.
        if r == 1 || c == 16 || n == 3 {
            c
        } else if (c == 384 && (matches!(self.pixels(), 4096 | 9216) || up))
            || (self.pixels() == 16384 && c == 192 && n == 384)
        {
            64
        } else {
            32
        }
    }
}

/// Single-decode debug capture compatible with tools/trace_sage_vae.py.
/// Copies only live HWC tensors, except for explicitly labelled norm probes.
/// The manifest is written last so an interrupted dump has no success marker.
struct Trace {
    dir: PathBuf,
    all: bool,
    nodes: Map<String, Value>,
}

impl Trace {
    fn open() -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("ANIMA_SAGE_VAE_TRACE") else {
            return Ok(None);
        };
        let dir = PathBuf::from(path);
        if let Some(parent) = dir.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(&dir).with_context(|| {
            format!(
                "ANIMA_SAGE_VAE_TRACE requires a new directory: {}",
                dir.display()
            )
        })?;
        Ok(Some(Self {
            dir,
            all: std::env::var_os("ANIMA_SAGE_VAE_TRACE_ALL").is_some_and(|v| v == "1"),
            nodes: Map::new(),
        }))
    }

    fn selected(&self, name: &str) -> bool {
        self.all
            || matches!(name, "conv2.in" | "conv2" | "decoder.conv1" | "decoder")
            || name.starts_with("decoder.middle.0")
            || name.starts_with("decoder.middle.1")
    }

    fn write(&mut self, name: &str, grid: Grid, words: &[u16], replay: bool) -> Result<()> {
        ensure!(
            !words.is_empty() && words.len().is_multiple_of(grid.pixels()),
            "invalid HWC shape for {name}"
        );
        ensure!(
            words.iter().all(|x| x & 0x7f80 != 0x7f80),
            "nonfinite BF16 {name}"
        );
        let file = format!("{name}.bin");
        let mut out = File::create_new(self.dir.join(&file))?;
        // Keep host staging bounded even for full-size feature maps.
        let mut bytes = Vec::with_capacity(1 << 16);
        for chunk in words.chunks(1 << 15) {
            bytes.clear();
            bytes.extend(chunk.iter().flat_map(|v| v.to_le_bytes()));
            out.write_all(&bytes)?;
        }
        let index = self.nodes.len();
        self.nodes.insert(
            name.to_owned(),
            json!({
                "file": file, "index": index, "shape": [grid.height, grid.width, words.len() / grid.pixels()],
                "dtype": "bfloat16", "layout": "HWC", "bytes": size_of_val(words),
                "origin": if replay { "norm_replay" } else { "live" }
            }),
        );
        Ok(())
    }

    fn finish(self) -> Result<()> {
        let out = File::create_new(self.dir.join("manifest.json"))?;
        serde_json::to_writer_pretty(
            out,
            &json!({
                "backend": "cuda", "all": self.all, "byte_order": "little", "nodes": self.nodes
            }),
        )?;
        Ok(())
    }
}

pub(super) struct Decoder {
    trace: Option<Trace>,
    stream: Arc<CudaStream>,
    capture: Capture,
    model: Weights,
    lt: Session,
    ops: Arc<CudaModule>,
    // One live packing per parameter. Repack only if an image-size change
    // selects another channel traversal for that same immutable weight.
    cache: HashMap<String, (usize, Rc<Buf>)>,
    // Only the six rectangular 192-channel residual projections need two
    // simultaneous orders. Drop those additional weights on size changes.
    tail: HashMap<String, (usize, Rc<Buf>)>,
}

impl Decoder {
    /// The engine loads its embedded Wan module on this stream's CUDA context.
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        model: Weights,
        ops: Arc<CudaModule>,
        capture: Capture,
        dit: &Session,
    ) -> Result<Self> {
        ensure!(
            stream.context().compute_capability()? == (8, 9),
            "expected SM89"
        );
        stream.context().bind_to_thread()?;
        Ok(Self {
            trace: None,
            stream: stream.clone(),
            capture,
            model,
            lt: dit.decoder(stream)?,
            ops,
            cache: HashMap::new(),
            tail: HashMap::new(),
        })
    }

    fn dump(&mut self, name: &str, grid: Grid, data: &Buf, replay: bool) -> Result<()> {
        if let Some(t) = &mut self.trace
            && t.selected(name)
        {
            self.capture.stage("sage.vae.trace");
            let mut words = self
                .capture
                .download(&self.stream, "sage.vae.trace", data)?;
            let mut logical = grid;
            if matches!((grid.width, grid.height), (416, 610) | (608, 418)) {
                // The middle of [.., C64(cut), C32(cut-1), ..] is live
                // on the device. Retain both extra rows in a separate trace
                // and compare the stitched image in the original 117 nodes.
                logical.height -= 2;
                ensure!(
                    words.len() == grid.pixels() * 192 && name.starts_with("decoder.upsamples."),
                    "invalid Wan overlap trace"
                );
                let start = 2 * logical.height.div_ceil(3) * grid.width * 192;
                let seam = start..start + 2 * grid.width * 192;
                let folder = t.dir.join("seams");
                fs::create_dir_all(&folder)?;
                let mut out = File::create_new(folder.join(format!("{name}.bin")))?;
                let bytes: Vec<u8> = words.drain(seam).flat_map(u16::to_le_bytes).collect();
                out.write_all(&bytes)?;
            }
            t.write(name, logical, &words, replay)?;
        }
        Ok(())
    }

    /// The pipeline counts the common Lt workspace once alongside the DiT.
    pub(super) fn resident_bytes(&self) -> u64 {
        self.cache
            .values()
            .chain(self.tail.values())
            .map(|(_, w)| w.num_bytes() as u64)
            .sum()
    }

    // A stripe of zero denotes an unpacked vector. Replacement happens after
    // successful upload. Rc and stream ordering protect any outstanding use
    // of the old layout without retaining multiple resolutions in the cache.
    fn parameter(
        &mut self,
        name: &str,
        words: usize,
        planes: usize,
        stripe: usize,
        tail: bool,
        pack: impl FnOnce(&[[u8; 2]]) -> Vec<u16>,
    ) -> Result<Rc<Buf>> {
        let cache = if tail {
            &mut self.tail
        } else {
            &mut self.cache
        };
        if let Some((cached, buf)) = cache.get(name) {
            ensure!(buf.len() == words, "inconsistent cached shape for {name}");
            if *cached == stripe {
                return Ok(Rc::clone(buf));
            }
        }
        let bytes = self
            .model
            .bf16_bytes(name)?
            .with_context(|| format!("expected BF16 {name}"))?;
        ensure!(
            words.checked_mul(planes).and_then(|n| n.checked_mul(2)) == Some(bytes.len()),
            "wrong size for {name}"
        );
        let packed = pack(bytes.as_chunks::<2>().0);
        ensure!(packed.len() == words, "invalid packed length for {name}");
        let buf = Rc::new(
            self.capture
                .upload(&self.stream, "sage.vae.weight", &packed)?,
        );
        cache.insert(name.to_owned(), (stripe, Rc::clone(&buf)));
        Ok(buf)
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<Rc<Buf>> {
        ensure!(
            self.model.shape(name).is_some_and(
                |shape| shape.first() == Some(&len) && shape[1..].iter().all(|&n| n == 1)
            ),
            "invalid channel vector {name}"
        );
        self.parameter(name, len, 1, 0, false, |raw| {
            raw.iter().copied().map(u16::from_le_bytes).collect()
        })
    }

    fn conv(&mut self, x: &Buf, prefix: &str, grid: Grid, up: bool) -> Result<Buf> {
        self.conv_with_stripe(x, prefix, grid, up, None, None)
    }

    // Only the fixed-input probe supplies a channel order. Its spatial
    // tiles may be individual Forge strips, not entire decoder stages.
    fn conv_with_stripe(
        &mut self,
        x: &Buf,
        prefix: &str,
        grid: Grid,
        up: bool,
        override_stripe: Option<usize>,
        skip: Option<Buf>,
    ) -> Result<Buf> {
        ensure!(
            (1..=1216).contains(&grid.width)
                && (1..=1216).contains(&grid.height)
                && grid.width.is_multiple_of(8)
                && grid.pixels() <= 1024 * 1024
                && grid.pixels().is_multiple_of(64),
            "invalid convolution grid"
        );
        let name = format!("{prefix}.weight");
        let shape = self
            .model
            .shape(&name)
            .with_context(|| format!("missing {name}"))?;
        let (n, c, time, r) = match *shape {
            [n, c, time, r, s] if r == s => (n, c, time, r),
            [n, c, r, s] if r == s => (n, c, 1, r),
            _ => anyhow::bail!("invalid {name} layout"),
        };
        ensure!(
            matches!(r, 1 | 3)
                && matches!(time, 1 | 3)
                && matches!(c, 16 | 96 | 192 | 384)
                && matches!(n, 3 | 16 | 96 | 192 | 384 | 1152)
                && Arc::ptr_eq(x.stream(), &self.stream)
                && (!up || r == 3),
            "invalid convolution {name}"
        );
        let output = if up { grid.upsample()? } else { grid };
        self.capture.stage(if up {
            "sage.vae.upsample"
        } else if r == 1 {
            "sage.vae.conv1"
        } else {
            "sage.vae.conv3"
        });
        // A single frame observes just the last causal plane. Convert
        // [out,in,t,r,s] -> [out,r,s,in] by moving the raw BF16 words.
        let k = r * r * c;
        let pixels = output.pixels();
        let (stripe, split) = override_stripe
            .map_or_else(|| grid.order(prefix, r, c, n, up), |order| (order, pixels));
        ensure!(
            split > 0 && split <= pixels && (split * n).is_multiple_of(256),
            "invalid Wan split"
        );
        ensure!(
            split == pixels || (!up && (c, n, r, stripe) == (192, 192, 3, 64)),
            "invalid alternate order"
        );
        let overlap = split != pixels;
        let (input, output, split) = if overlap && prefix.ends_with(".residual.2") {
            (grid, output.intermediate(), split + grid.width)
        } else if overlap && prefix.ends_with(".residual.6") {
            (grid.intermediate(), output, split)
        } else {
            ensure!(!overlap, "unexpected Wan dual-order layer");
            (grid, output, split)
        };
        let pixels = output.pixels();
        ensure!(
            x.len() == input.pixels() * c && split <= pixels && (split * n).is_multiple_of(256),
            "invalid physical Wan convolution shape"
        );
        ensure!(
            stripe > 0
                && stripe.is_multiple_of(8)
                && c.is_multiple_of(stripe)
                && (stripe == c || (r == 3 && c != 16 && n != 3)),
            "invalid Wan channel strip"
        );
        if self.trace.is_some() {
            eprintln!(
                "vae-conv {prefix} {}x{} C={c} N={n} R={r} up={up} stripe={stripe} split={split}",
                grid.width, grid.height
            );
        }
        let pack = |stripe: usize, raw: &[[u8; 2]]| {
            let mut packed = vec![0u16; n * k];
            for o in 0..n {
                for i in 0..c {
                    let from = ((o * c + i) * time + time - 1) * r * r;
                    for j in 0..r * r {
                        let offset = (i / stripe * r * r + j) * stripe + i % stripe;
                        packed[o * k + offset] = u16::from_le_bytes(raw[from + j]);
                    }
                }
            }
            packed
        };
        let w = self.parameter(&name, n * k, time, stripe, false, |raw| pack(stripe, raw))?;
        let tail = if split < pixels {
            Some(self.parameter(&name, n * k, time, 32, true, |raw| pack(32, raw))?)
        } else {
            None
        };
        let bias = self.vector(&format!("{prefix}.bias"), n)?;
        let fused = skip.is_some();
        let mut y = if let Some(skip) = skip {
            ensure!(
                cfg!(feature = "experimental-vae-skip")
                    && !up
                    && r == 3
                    && prefix.ends_with(".residual.6")
                    && matches!(n, 96 | 192 | 384)
                    && c == n
                    && skip.len() == pixels * n
                    && Arc::ptr_eq(skip.stream(), &self.stream),
                "invalid in-place Wan shortcut"
            );
            skip
        } else if cfg!(feature = "experimental-vae-tiles") && c != 16 && n != 3 {
            // SAFETY: only the tiled path uses this allocation. Disjoint bias
            // launches initialize [0,pixels*n) on this stream before any dump
            // or consumer. On failure the unwritten suffix is dropped unread.
            // CUDA owns the aligned buffer and orders its release after writes.
            unsafe { self.stream.alloc::<u16>(pixels * n)? }
        } else {
            self.stream.alloc_zeros::<u16>(pixels * n)?
        };
        if !up && (c, r, n) == (16, 3, 384) {
            let fixed = (grid.width, grid.height) == (64, 64);
            let kernel = self.ops.load_function(if fixed {
                "first_conv_b"
            } else {
                "first_conv_hw_b"
            })?;
            {
                let _event = self.capture.begin(&self.stream, "sage.vae.first_conv")?;
                let width = grid.width as i32;
                let height = grid.height as i32;
                // SAFETY: each CTA covers 16 pixels x 128 output channels,
                // exactly tiling [H*W,384]. Both variants read aligned BF16
                // pairs from [H,W,16] and [384,9,16] with zero exterior taps.
                // Only the dynamic ABI takes W,H. The bias has 384 entries,
                // and cudarc guards order all uses before stream release.
                unsafe {
                    let mut args = self.stream.launch_builder(&kernel);
                    args.arg(x).arg(w.as_ref()).arg(bias.as_ref()).arg(&mut y);
                    if !fixed {
                        args.arg(&width).arg(&height);
                    }
                    args.launch(config(pixels / 16, 3, 1, 128))?;
                }
            }
            self.dump(prefix, output, &y, false)?;
            return Ok(y);
        }
        if n == 3 {
            ensure!(
                !up && (c, r) == (96, 3)
                    && grid.width.is_multiple_of(16)
                    && grid.height.is_multiple_of(8),
                "invalid RGB projection"
            );
            let kernel = self
                .ops
                .load_function(if (grid.width, grid.height) == (512, 512) {
                    "rgb_b"
                } else {
                    "rgb_hw_b"
                })?;
            {
                let _event = self.capture.begin(&self.stream, "sage.vae.rgb")?;
                // SAFETY: the exact grid defines W,H for the dynamic kernel.
                // Every CTA writes 16x8 disjoint RGB pixels.
                // The shared 10x18 halo uses 48 aligned input pairs and one
                // padding word per pixel, with a full CTA barrier before
                // reads. The checked 3x9x96 filter and 3 biases are immutable.
                // All stream-owned allocations outlive their queued uses.
                unsafe {
                    self.stream
                        .launch_builder(&kernel)
                        .arg(x)
                        .arg(w.as_ref())
                        .arg(bias.as_ref())
                        .arg(&mut y)
                        .launch(config(grid.width / 16, grid.height / 8, 1, 128))?;
                }
            }
            self.dump(prefix, output, &y, false)?;
            return Ok(y);
        }
        let mut post = if fused && self.trace.as_ref().is_some_and(|t| t.selected(prefix)) {
            Some(self.stream.alloc_zeros::<u16>(pixels * n)?)
        } else {
            None
        };
        let column = self.ops.load_function("col_b")?;
        let finish = self.ops.load_function("bias_b")?;
        let wide = cfg!(feature = "experimental-vae-tiles")
            .then(|| {
                self.ops
                    .load_function(if fused { "bias_skip8_b" } else { "bias8_b" })
            })
            .transpose()?;
        let mut col: Option<Buf> = None;
        let mut first = 0;
        while first < pixels {
            let (order, weight, end) = if first < split {
                (stripe, &w, split)
            } else {
                (32, tail.as_ref().context("missing C32 layout")?, pixels)
            };
            let rows = TILE.min(end - first);
            // An artificial cut would change the Lt heuristic at the
            // boundary. Use a full initialized im2col allocation there.
            // Unused rows are independent and never reach the bias store.
            // SM89 Lt also changes the reduction at the final 4096x96
            // rectangle tile. Keep the same geometry as the preceding rows.
            let m = if overlap || (rows, n, k) == (4096, 96, 864) {
                TILE
            } else {
                rows
            };
            ensure!((rows * n).is_multiple_of(256), "unaligned Wan bias tile");
            if r == 3 && col.as_ref().is_none_or(|buf| buf.len() != m * k) {
                col = Some(if cfg!(feature = "experimental-vae-tiles") && rows == m {
                    // SAFETY: col_b writes all m*k words including zero taps
                    // before Lt reads this aligned allocation on the same
                    // stream. Failure drops it unread in stream order.
                    unsafe { self.stream.alloc::<u16>(m * k)? }
                } else {
                    self.stream.alloc_zeros(m * k)?
                });
            }
            let slice;
            let a = if let Some(ref mut dst) = col {
                let _event = self.capture.begin(&self.stream, "sage.vae.im2col")?;
                let source = if first < split {
                    first
                } else {
                    // The second C32 region starts one row above the cut
                    // in conv1, and skips the two C64/C32 copies in conv2.
                    first + input.pixels() - output.pixels()
                };
                ensure!(
                    source + rows <= input.pixels() * if up { 4 } else { 1 },
                    "invalid Wan source interval"
                );
                // SAFETY: driver allocations are aligned for uint4 and c is
                // divisible by eight BF16s. Each block writes exactly 9*c
                // words, checks both upsampled coordinates against H and W,
                // and finishes before the same stream projects or reuses dst.
                unsafe {
                    self.stream
                        .launch_builder(&column)
                        .arg(x)
                        .arg(&mut *dst)
                        .arg(&(source as i32))
                        .arg(&(input.width as i32))
                        .arg(&(input.height as i32))
                        .arg(&((c / 8) as i32))
                        .arg(&i32::from(up))
                        .arg(&((order / 8) as i32))
                        .launch(config(rows, 1, 1, 128))?;
                }
                &*dst
            } else if pixels == rows {
                x
            } else {
                let _event = self
                    .capture
                    .copy(&self.stream, "sage.vae.slice", rows * c * 2)?;
                slice = self
                    .stream
                    .clone_dtod(&x.slice(first * c..(first + rows) * c))?;
                &slice
            };
            let product = {
                let _event = self.capture.begin(&self.stream, "cublaslt.sage.vae")?;
                self.lt.project(a, weight, [m, n, k], Dtype::BF16, None)?
            };
            let _event = self.capture.begin(
                &self.stream,
                if fused {
                    "sage.vae.bias_skip"
                } else {
                    "sage.vae.bias"
                },
            )?;
            let lanes = tile_lanes(rows * n, n);
            ensure!(!fused || lanes == 8, "unaligned fused Wan tile");
            let kernel = if lanes == 8 {
                wide.as_ref().context("missing vector bias")?
            } else {
                &finish
            };
            // SAFETY: rows*n is a multiple of 256. The exact grid consumes
            // the first rows*n words and a length-n bias, writing the disjoint tile
            // [first,first+rows) of y. All naturally aligned buffers are
            // stream ordered through the product's last read and release.
            // CUDA base addresses are 16-byte aligned. For eight lanes n
            // and the store offset are multiples of eight, with no partial CTA.
            // When fused, y owns the initialized skip. Each thread reads its
            // own vector before replacing it. Only this ABI accepts an extra
            // device pointer, either a disjoint full-sized stream-ordered
            // trace buffer or a null CUdeviceptr guarded by the kernel.
            unsafe {
                let width = (n / lanes) as i32;
                let offset = (first * n / lanes) as i32;
                let mut args = self.stream.launch_builder(kernel);
                args.arg(&product)
                    .arg(bias.as_ref())
                    .arg(&mut y)
                    .arg(&width)
                    .arg(&offset);
                if fused {
                    if let Some(trace) = post.as_mut() {
                        args.arg(trace);
                    } else {
                        args.arg(&0u64);
                    }
                }
                args.launch(config(rows * n / lanes / 256, 1, 1, 256))?;
            }
            first += rows;
        }
        if let Some(trace) = post.as_ref() {
            self.dump(prefix, output, trace, false)?;
        } else if !fused {
            self.dump(prefix, output, &y, false)?;
        }
        Ok(y)
    }

    fn norm(&mut self, x: &Buf, prefix: &str, grid: Grid, silu: bool) -> Result<Buf> {
        self.capture.stage("sage.vae.norm");
        let y = self.norm_kernel(x, prefix, grid, silu)?;
        if self.trace.as_ref().is_some_and(|t| t.selected(prefix)) {
            if silu {
                // The fused launch only materializes the activation. Observe
                // the pre-SiLU BF16 output with the same input and weights,
                // without replacing the live result or reusing this probe.
                self.capture.stage("sage.vae.trace");
                let probe = self.norm_kernel(x, prefix, grid, false)?;
                self.dump(prefix, grid, &probe, true)?;
                let (parent, index) = prefix.rsplit_once('.').context("invalid Wan norm key")?;
                let activation = match index {
                    "0" => "1",
                    "3" => "4",
                    _ => anyhow::bail!("unexpected fused norm {prefix}"),
                };
                self.dump(&format!("{parent}.{activation}"), grid, &y, false)?;
            } else {
                self.dump(prefix, grid, &y, false)?;
            }
        }
        Ok(y)
    }

    fn norm_kernel(&mut self, x: &Buf, prefix: &str, grid: Grid, silu: bool) -> Result<Buf> {
        let rows = grid.pixels();
        let c = x.len() / rows;
        ensure!(
            matches!(c, 96 | 192 | 384)
                && x.len() == rows * c
                && Arc::ptr_eq(x.stream(), &self.stream),
            "invalid {prefix}"
        );
        let gamma = self.vector(&format!("{prefix}.gamma"), c)?;
        let mut y = self.stream.alloc_zeros::<u16>(x.len())?;
        let norm = self.ops.load_function("wan_norm_b")?;
        let _event = self.capture.begin(
            &self.stream,
            if silu {
                "sage.vae.norm_silu"
            } else {
                "sage.vae.norm"
            },
        )?;
        // SAFETY: eight half-warps per CTA own eight distinct pixels. All
        // lanes participate in shuffles with independent 16-lane groups.
        // All pixel counts are multiples of 64. Each row and gamma have c words.
        // BF16 slices are naturally aligned and freed in stream order.
        unsafe {
            self.stream
                .launch_builder(&norm)
                .arg(x)
                .arg(gamma.as_ref())
                .arg(&mut y)
                .arg(&(c as i32))
                .arg(&i32::from(silu))
                .launch(config(rows / 8, 1, 1, 128))?;
        }
        Ok(y)
    }

    fn add(&self, x: &Buf, mut y: Buf) -> Result<Buf> {
        self.capture.stage("sage.vae.residual");
        ensure!(
            x.len() == y.len()
                && (1..=i32::MAX as usize).contains(&x.len())
                && x.len().is_multiple_of(256)
                && Arc::ptr_eq(x.stream(), &self.stream)
                && Arc::ptr_eq(y.stream(), &self.stream),
            "invalid VAE residual"
        );
        let lanes = tile_lanes(x.len(), x.len());
        let add = self.ops.load_function(if lanes == 8 {
            "residual8_b"
        } else {
            "residual_b"
        })?;
        let _event = self.capture.begin(&self.stream, "sage.vae.residual")?;
        // SAFETY: one thread per 1 or 8 BF16 words. Both full allocations
        // are 16-byte aligned and exactly tiled. Each thread reads its
        // unique y segment before overwriting it, x is distinct.
        // Both allocations remain live on this stream until their last use.
        unsafe {
            self.stream
                .launch_builder(&add)
                .arg(x)
                .arg(&mut y)
                .launch(config(x.len() / lanes / 256, 1, 1, 256))?;
        }
        Ok(y)
    }

    fn resnet(&mut self, x: Buf, prefix: &str, grid: Grid) -> Result<Buf> {
        let mut y = self.norm(&x, &format!("{prefix}.residual.0"), grid, true)?;
        y = self.conv(&y, &format!("{prefix}.residual.2"), grid, false)?;
        y = self.norm(
            &y,
            &format!("{prefix}.residual.3"),
            grid.intermediate(),
            true,
        )?;
        let last = format!("{prefix}.residual.6");
        if cfg!(feature = "experimental-vae-skip")
            && self
                .model
                .shape(&format!("{last}.weight"))
                .and_then(|s| s.first())
                .is_some_and(|&n| n.checked_mul(grid.pixels()) == Some(x.len()))
        {
            let out = self.conv_with_stripe(&y, &last, grid, false, None, Some(x))?;
            self.dump(prefix, grid, &out, false)?;
            return Ok(out);
        }
        y = self.conv(&y, &last, grid, false)?;
        let out = if x.len() != y.len() {
            let skip = self.conv(&x, &format!("{prefix}.shortcut"), grid, false)?;
            self.add(&skip, y)?
        } else {
            self.add(&x, y)?
        };
        self.dump(prefix, grid, &out, false)?;
        Ok(out)
    }

    fn attention(&mut self, x: Buf, grid: Grid) -> Result<Buf> {
        let rows = grid.pixels();
        ensure!(
            x.len() == rows * 384 && rows.is_multiple_of(64),
            "invalid spatial attention shape"
        );
        let norm = self.norm(&x, "decoder.middle.1.norm", grid, false)?;
        let mut qkv = self.conv(&norm, "decoder.middle.1.to_qkv", grid, false)?;
        ensure!(qkv.len() == rows * 1152, "invalid spatial QKV");
        self.capture.stage("sage.vae.attention");
        let mut y = self.stream.alloc_zeros::<u16>(x.len())?;
        let kernel = self
            .ops
            .load_function(if cfg!(feature = "experimental-wan-layout") {
                let pack = self.ops.load_function("wan_pack_qkv_b")?;
                let _event = self.capture.begin(&self.stream, "sage.vae.pack_qkv")?;
                // SAFETY: qkv is the sole owner of rows*1152 aligned BF16s.
                // Each CTA snapshots its disjoint 16 rows before overwriting
                // them with three 16x384 planes. All vectors are aligned, and
                // trace copies, packing, attention and free share this stream.
                unsafe {
                    self.stream
                        .launch_builder(&pack)
                        .arg(&mut qkv)
                        .launch(config(rows / 16, 1, 1, 256))?;
                }
                "spatial_packed_b"
            } else if rows == 4096 {
                "spatial_b"
            } else {
                "spatial_hw_b"
            })?;
        // SAFETY: each CTA has four full warps of 16 queries and owns one
        // of three disjoint groups of 128 output columns. The x grid gives
        // the exact row count divided by 64. A trailing half tile skips the
        // missing K/V loads and masks those scores before normalization.
        // QKV is 4-byte aligned, packed loads start at even BF16 channels.
        // Packed K/V use 8-byte loads at multiples of four BF16s within
        // each complete 16-row plane, including a trailing 64-key group.
        // The same stream orders projection, attention and release.
        unsafe {
            let _event = self.capture.begin(&self.stream, "sage.vae.sdpa")?;
            self.stream
                .launch_builder(&kernel)
                .arg(&qkv)
                .arg(&mut y)
                .launch(config(rows / 64, 3, 1, 128))?;
        }
        self.dump("decoder.middle.1.proj.in", grid, &y, false)?;
        let y = self.conv(&y, "decoder.middle.1.proj", grid, false)?;
        let out = self.add(&x, y)?;
        self.dump("decoder.middle.1", grid, &out, false)?;
        Ok(out)
    }

    /// Decode channel-major latent values to interleaved RGB in Wan's native range.
    pub(super) fn decode(&mut self, z: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        self.capture.stage("sage.vae.input");
        let mut grid = Grid::latent(width, height)?;
        let rows = grid.pixels();
        ensure!(
            z.len() == rows * 16 && z.iter().all(|v| v.is_finite()),
            "invalid VAE latent"
        );
        self.stream.context().bind_to_thread()?;
        self.trace = Trace::open()?;
        if !matches!((width, height), (832, 1216) | (1216, 832)) {
            self.tail.clear();
        }
        let mut input = vec![0u16; z.len()];
        for (i, pixel) in input.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            for c in 0..16 {
                pixel[c] = bf16::from_f32(z[c * rows + i] * STD[c] + MEAN[c]).to_bits();
            }
        }
        let mut x = self
            .capture
            .upload(&self.stream, "sage.vae.input", &input)?;
        self.dump("conv2.in", grid, &x, false)?;
        x = self.conv(&x, "conv2", grid, false)?;
        x = self.conv(&x, "decoder.conv1", grid, false)?;
        x = self.resnet(x, "decoder.middle.0", grid)?;
        x = self.attention(x, grid)?;
        x = self.resnet(x, "decoder.middle.2", grid)?;
        for i in 0..15 {
            let prefix = format!("decoder.upsamples.{i}");
            if i % 4 == 3 {
                x = self.conv(&x, &format!("{prefix}.resample.1"), grid, true)?;
                grid = grid.upsample()?;
                self.dump(&prefix, grid, &x, false)?;
            } else {
                x = self.resnet(x, &prefix, grid)?;
            }
        }
        x = self.norm(&x, "decoder.head.0", grid, true)?;
        x = self.conv(&x, "decoder.head.2", grid, false)?;
        ensure!(
            (grid.width, grid.height) == (width, height) && x.len() == width * height * 3,
            "invalid VAE output"
        );
        self.capture.stage("sage.vae.output");
        let words = self.capture.download(&self.stream, "sage.vae.output", &x)?;
        if let Some(mut trace) = self.trace.take() {
            trace.write("decoder", grid, &words, false)?;
            trace.finish()?;
        }
        let image: Vec<_> = words
            .into_iter()
            .map(|b| bf16::from_bits(b).to_f32())
            .collect();
        ensure!(image.iter().all(|x| x.is_finite()), "non-finite VAE output");
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wan_tile_alignment() {
        assert_eq!(tile_lanes(256, 16), 1);
        assert_eq!(tile_lanes(6144, 3), 1);
        assert_eq!(
            tile_lanes(6144, 96),
            if cfg!(feature = "experimental-vae-tiles") {
                8
            } else {
                1
            }
        );
    }

    #[test]
    #[ignore = "requires SM89"]
    fn wan_vector_rounding() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        ensure!(ctx.compute_capability()? == (8, 9), "expected SM89");
        let stream = ctx.default_stream();
        let module = ctx.load_module(super::super::aux_ptx(true)?)?;
        let make = |len, seed: usize| -> Result<_> {
            let data: Vec<_> = (0..len)
                .map(|i: usize| {
                    bf16::from_f32(((i * seed % 1021) as f32 - 510.0) / 233.0).to_bits()
                })
                .collect();
            Ok(stream.clone_htod(&data)?)
        };
        for width in [16, 96, 192, 384, 1152] {
            let words = 128 * width;
            let offset = 16 * width;
            let size = words + 2 * offset;
            let product = make(words, 173)?;
            let bias = make(width, 47)?;
            let residual = make(size, 97)?;
            let run = |lanes, post: &str, add: &str| -> Result<_> {
                let post = module.load_function(post)?;
                let add = module.load_function(add)?;
                let mut y = stream.alloc_zeros::<u16>(size)?;
                // SAFETY: all four buffers start on CUDA allocation boundaries,
                // both guards and the inner rows are whole vectors. The two
                // exact grids touch only the inner region and then the whole
                // output respectively. Copies and frees use the same stream.
                unsafe {
                    stream
                        .launch_builder(&post)
                        .arg(&product)
                        .arg(&bias)
                        .arg(&mut y)
                        .arg(&((width / lanes) as i32))
                        .arg(&((offset / lanes) as i32))
                        .launch(config(words / lanes / 256, 1, 1, 256))?;
                }
                let intermediate = stream.clone_dtoh(&y)?;
                // SAFETY: same alignment, allocation and lifetime as above.
                // The guards together span 32*width words. Process the full
                // buffer with 64 threads per block, without a partial block.
                unsafe {
                    stream
                        .launch_builder(&add)
                        .arg(&residual)
                        .arg(&mut y)
                        .launch(config(size / lanes / 64, 1, 1, 64))?;
                }
                Ok((intermediate, stream.clone_dtoh(&y)?))
            };
            let scalar = run(1, "bias_b", "residual_b")?;
            let wide = run(8, "bias8_b", "residual8_b")?;
            ensure!(scalar.0 == wide.0, "bias difference at width {width}");
            ensure!(scalar.1 == wide.1, "residual difference at width {width}");
            let fused = module.load_function("bias_skip8_b")?;
            for record in [false, true] {
                let mut skip = stream.clone_dtod(&residual)?;
                let mut trace = stream.alloc_zeros::<u16>(size)?;
                // SAFETY: aligned complete vectors, disjoint input, skip and
                // optional trace on one stream. The offset and exact grid
                // exclude both guards. Null suppresses all trace stores.
                unsafe {
                    let w = (width / 8) as i32;
                    let pos = (offset / 8) as i32;
                    let mut args = stream.launch_builder(&fused);
                    args.arg(&product)
                        .arg(&bias)
                        .arg(&mut skip)
                        .arg(&w)
                        .arg(&pos);
                    if record {
                        args.arg(&mut trace);
                    } else {
                        args.arg(&0u64);
                    }
                    args.launch(config(words / 8 / 256, 1, 1, 256))?;
                }
                ensure!(
                    stream.clone_dtoh(&skip)? == scalar.1,
                    "fused residual mismatch {width}"
                );
                if record {
                    ensure!(
                        stream.clone_dtoh(&trace)? == scalar.0,
                        "fused trace mismatch {width}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires SM89"]
    fn wan_packed_spatial_matches_original() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        ensure!(ctx.compute_capability()? == (8, 9), "expected SM89");
        let stream = ctx.default_stream();
        let module = ctx.load_module(super::super::aux_ptx(true)?)?;
        let pack = module.load_function("wan_pack_qkv_b")?;
        let packed = module.load_function("spatial_packed_b")?;
        for rows in [64usize, 128, 192, 4096, 9216, 15808, 16384] {
            let original = module.load_function(if rows == 4096 {
                "spatial_b"
            } else {
                "spatial_hw_b"
            })?;
            let inputs: Vec<u16> = (0..rows * 1152)
                .map(|i| {
                    let v = (i as u32).wrapping_mul(2654435761).rotate_left(13);
                    bf16::from_f32(((v >> 19) as f32 - 4096.0) / 2048.0).to_bits()
                })
                .collect();
            let mut qkv = stream.clone_htod(&inputs)?;
            let mut reference = stream.alloc_zeros::<u16>(rows * 384)?;
            let mut output = stream.alloc_zeros::<u16>(rows * 384)?;
            // SAFETY: full aligned allocations with exact complete tiles.
            // Each 16-row pack snapshots its input after the reference
            // read. The 64-row grids write disjoint 128-channel thirds.
            // Launches, host copies and releases all use the same stream.
            unsafe {
                stream
                    .launch_builder(&original)
                    .arg(&qkv)
                    .arg(&mut reference)
                    .launch(config(rows / 64, 3, 1, 128))?;
                stream
                    .launch_builder(&pack)
                    .arg(&mut qkv)
                    .launch(config(rows / 16, 1, 1, 256))?;
                stream
                    .launch_builder(&packed)
                    .arg(&qkv)
                    .arg(&mut output)
                    .launch(config(rows / 64, 3, 1, 128))?;
            }
            let expected = stream.clone_dtoh(&reference)?;
            let actual = stream.clone_dtoh(&output)?;
            ensure!(expected.iter().any(|v| *v != 0), "empty reference");
            if let Some(i) = expected.iter().zip(&actual).position(|(a, b)| a != b) {
                anyhow::bail!("{rows} rows, word {i}: {} vs {}", expected[i], actual[i]);
            }
        }
        Ok(())
    }

    #[test]
    fn wan_dynamic_tiles_and_offsets() -> Result<()> {
        for (width, height, rows, tail) in [
            (512, 512, 4096, 0),
            (768, 768, 9216, 0),
            (1024, 1024, 16384, 0),
            (832, 1216, 15808, 64),
            (1216, 832, 15808, 64),
        ] {
            let mut grid = Grid::latent(width, height)?;
            assert_eq!(grid.pixels(), rows);
            assert_eq!(grid.pixels() % 128, tail);
            for level in 0..=3 {
                let pixels = grid.pixels();
                assert!(pixels.is_multiple_of(64));
                for first in (0..pixels).step_by(TILE) {
                    let count = TILE.min(pixels - first);
                    assert!((1..=8192).contains(&count));
                    for c in [16, 96, 192, 384, 1152] {
                        assert!((count * c).is_multiple_of(256));
                        assert!(i32::try_from((first + count) * c).is_ok());
                    }
                }
                if level < 3 {
                    grid = grid.upsample()?;
                }
            }
            assert_eq!(grid, Grid { width, height });
            assert!(grid.width.is_multiple_of(16) && grid.height.is_multiple_of(8));
        }
        for (w, h) in [(0, 0), (512, 1024), (1216, 1216), (usize::MAX, 832)] {
            assert!(Grid::latent(w, h).is_err());
        }
        Ok(())
    }

    #[test]
    fn rectangular_orders_follow_owned_rows() -> Result<()> {
        for (w, h, cut) in [(832, 1216, 406), (1216, 832, 278)] {
            let quarter = Grid::latent(w, h)?.upsample()?;
            let pixels = quarter.pixels();
            for i in [4, 5, 6] {
                let prefix = format!("decoder.upsamples.{i}.residual.6");
                assert_eq!(
                    quarter.order(&prefix, 3, 384, 384, false),
                    (if i == 4 { 32 } else { 64 }, pixels)
                );
            }
            let half = quarter.upsample()?;
            let (stripe, split) = half.order("decoder.upsamples.8.residual.2", 3, 192, 192, false);
            assert_eq!((stripe, split), (64, cut * half.width));
            let physical = half.intermediate();
            assert_eq!(physical.height, half.height + 2);
            assert!(physical.pixels().is_multiple_of(64));
            assert_eq!(half.pixels() + half.width * 2, physical.pixels());
            assert_eq!(quarter.intermediate(), quarter);
            assert!(split < half.pixels() && (split * 192).is_multiple_of(256));
            assert_eq!(
                half.order("decoder.upsamples.11.resample.1", 3, 192, 96, true),
                (32, w * h)
            );
        }
        Ok(())
    }

    #[test]
    fn wan_stripes_depend_on_spatial_size() -> Result<()> {
        let small = Grid::latent(512, 512)?;
        let large = Grid::latent(1024, 1024)?;
        assert_eq!(small.stripe(3, 384, 384, false), 64);
        let medium = Grid::latent(768, 768)?;
        assert_eq!(medium.stripe(3, 384, 384, false), 64);
        assert_eq!(medium.upsample()?.stripe(3, 384, 384, false), 32);
        assert_eq!(large.stripe(3, 384, 384, false), 32);
        assert_eq!(large.stripe(3, 384, 192, true), 64);
        assert_eq!(small.upsample()?.stripe(3, 192, 384, false), 64);
        assert_eq!(large.upsample()?.stripe(3, 192, 384, false), 32);
        assert_eq!(small.stripe(1, 384, 1152, false), 384);
        assert_eq!(small.stripe(3, 96, 3, false), 96);
        Ok(())
    }
}
