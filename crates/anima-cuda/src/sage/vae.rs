//! Fixed 512² one-frame Wan decoder. Packed BF16 parameters belong to one
//! model and stream. Activations and decoded pixels are local to each call.
use super::{
    config,
    lt::{Dtype, LIMIT, Session},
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

    fn write(&mut self, name: &str, side: usize, words: &[u16], replay: bool) -> Result<()> {
        ensure!(
            matches!(side, 64 | 128 | 256 | 512)
                && !words.is_empty()
                && words.len().is_multiple_of(side * side),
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
                "file": file, "index": index, "shape": [side, side, words.len() / (side * side)],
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
    cache: HashMap<String, Rc<Buf>>,
}

impl Decoder {
    /// The engine loads its embedded Wan module on this stream's CUDA context.
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        model: Weights,
        ops: Arc<CudaModule>,
        capture: Capture,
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
            lt: Session::decoder(stream)?,
            ops,
            cache: HashMap::new(),
        })
    }

    fn dump(&mut self, name: &str, side: usize, data: &Buf, replay: bool) -> Result<()> {
        if let Some(t) = &mut self.trace
            && t.selected(name)
        {
            self.capture.stage("sage.vae.trace");
            let words = self
                .capture
                .download(&self.stream, "sage.vae.trace", data)?;
            t.write(name, side, &words, replay)?;
        }
        Ok(())
    }

    /// Device parameter payloads plus this decoder's private cuBLASLt workspace.
    pub(super) fn resident_bytes(&self) -> u64 {
        LIMIT as u64
            + self
                .cache
                .values()
                .map(|w| w.num_bytes() as u64)
                .sum::<u64>()
    }

    // Each exact parameter name has one layout in this immutable model. Return
    // a shared owner so projecting with it never clones the device allocation.
    fn parameter(
        &mut self,
        name: &str,
        words: usize,
        planes: usize,
        pack: impl FnOnce(&[[u8; 2]]) -> Vec<u16>,
    ) -> Result<Rc<Buf>> {
        if let Some(buf) = self.cache.get(name) {
            ensure!(buf.len() == words, "inconsistent cached shape for {name}");
            return Ok(Rc::clone(buf));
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
        self.cache.insert(name.to_owned(), Rc::clone(&buf));
        Ok(buf)
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<Rc<Buf>> {
        ensure!(
            self.model.shape(name).is_some_and(
                |shape| shape.first() == Some(&len) && shape[1..].iter().all(|&n| n == 1)
            ),
            "invalid channel vector {name}"
        );
        self.parameter(name, len, 1, |raw| {
            raw.iter().copied().map(u16::from_le_bytes).collect()
        })
    }

    fn conv(&mut self, x: &Buf, prefix: &str, side: usize, up: bool) -> Result<Buf> {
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
            matches!(side, 64 | 128 | 256 | 512)
                && matches!(r, 1 | 3)
                && matches!(time, 1 | 3)
                && matches!(c, 16 | 96 | 192 | 384)
                && matches!(n, 3 | 16 | 96 | 192 | 384 | 1152)
                && Arc::ptr_eq(x.stream(), &self.stream)
                && x.len() == side * side * c
                && (!up || (side < 512 && r == 3)),
            "invalid convolution {name}"
        );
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
        // The single-frame decoder fixes each weight's side and role.
        // Select the channel traversal seen in that layer's Forge trace.
        let stripe = if r == 1 || c == 16 || n == 3 {
            c
        } else if (c == 384 && (side == 64 || up)) || (side == 128 && c == 192 && n == 384) {
            64
        } else {
            32
        };
        ensure!(c.is_multiple_of(stripe), "invalid Wan channel strip");
        let w = self.parameter(&name, n * k, time, |raw| {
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
        })?;
        let bias = self.vector(&format!("{prefix}.bias"), n)?;
        let column = self.ops.load_function("col_b")?;
        let finish = self.ops.load_function("bias_b")?;
        let pixels = side * side * if up { 4 } else { 1 };
        let rows = TILE.min(pixels);
        let mut y = self.stream.alloc_zeros::<u16>(pixels * n)?;
        if !up && (side, c, r, n) == (64, 16, 3, 384) {
            let kernel = self.ops.load_function("first_conv_b")?;
            {
                let _event = self.capture.begin(&self.stream, "sage.vae.first_conv")?;
                // SAFETY: 256x3 CTAs tile [4096,384] without overlap.
                // Every warp covers 16x32 outputs and loads aligned BF16
                // pairs from the checked [64,64,16] and [384,9,16] tensors.
                // Boundary taps are zero, bias has 384 entries. All buffers
                // belong to the same stream and cudarc orders their release.
                unsafe {
                    self.stream
                        .launch_builder(&kernel)
                        .arg(x)
                        .arg(w.as_ref())
                        .arg(bias.as_ref())
                        .arg(&mut y)
                        .launch(config(256, 3, 1, 128))?;
                }
            }
            self.dump(prefix, side, &y, false)?;
            return Ok(y);
        }
        if !up && (side, c, r, n) == (512, 96, 3, 3) {
            let kernel = self.ops.load_function("rgb_b")?;
            {
                let _event = self.capture.begin(&self.stream, "sage.vae.rgb")?;
                // SAFETY: 32x64 CTAs each write 16x8 disjoint RGB pixels.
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
                        .launch(config(32, 64, 1, 128))?;
                }
            }
            self.dump(prefix, side, &y, false)?;
            return Ok(y);
        }
        let mut col = if r == 3 {
            Some(self.stream.alloc_zeros::<u16>(rows * k)?)
        } else {
            None
        };
        for first in (0..pixels).step_by(rows) {
            // 64² and all subsequent powers of four divide into complete
            // 4096/8192-row tiles. A 1x1 projection needs no im2col.
            let slice;
            let a = if let Some(ref mut dst) = col {
                let _event = self.capture.begin(&self.stream, "sage.vae.im2col")?;
                // SAFETY: driver allocations are aligned for uint4 and c is
                // divisible by eight BF16s. Each block writes exactly 9*c
                // words, checks the upsampled pixel before reading x, and
                // finishes before the same stream projects or reuses dst.
                unsafe {
                    self.stream
                        .launch_builder(&column)
                        .arg(x)
                        .arg(&mut *dst)
                        .arg(&(first as i32))
                        .arg(&(side as i32))
                        .arg(&((c / 8) as i32))
                        .arg(&i32::from(up))
                        .arg(&((stripe / 8) as i32))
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
                self.lt.project(a, &w, [rows, n, k], Dtype::BF16, None)?
            };
            let _event = self.capture.begin(&self.stream, "sage.vae.bias")?;
            // SAFETY: rows*n is a multiple of 256. The exact grid consumes
            // one BF16 tile and a length-n bias, writing the disjoint tile
            // [first,first+rows) of y. All naturally aligned buffers are
            // stream ordered through the product's last read and release.
            unsafe {
                self.stream
                    .launch_builder(&finish)
                    .arg(&product)
                    .arg(bias.as_ref())
                    .arg(&mut y)
                    .arg(&(n as i32))
                    .arg(&((first * n) as i32))
                    .launch(config(rows * n / 256, 1, 1, 256))?;
            }
        }
        // Save the entire post-bias tensor before any subsequent in-place add.
        self.dump(prefix, if up { side * 2 } else { side }, &y, false)?;
        Ok(y)
    }

    fn norm(&mut self, x: &Buf, prefix: &str, side: usize, silu: bool) -> Result<Buf> {
        self.capture.stage("sage.vae.norm");
        let y = self.norm_kernel(x, prefix, side, silu)?;
        if self.trace.as_ref().is_some_and(|t| t.selected(prefix)) {
            if silu {
                // The fused launch only materializes the activation. Observe
                // the pre-SiLU BF16 output with the same input and weights,
                // without replacing the live result or reusing this probe.
                self.capture.stage("sage.vae.trace");
                let probe = self.norm_kernel(x, prefix, side, false)?;
                self.dump(prefix, side, &probe, true)?;
                let (parent, index) = prefix.rsplit_once('.').context("invalid Wan norm key")?;
                let activation = match index {
                    "0" => "1",
                    "3" => "4",
                    _ => anyhow::bail!("unexpected fused norm {prefix}"),
                };
                self.dump(&format!("{parent}.{activation}"), side, &y, false)?;
            } else {
                self.dump(prefix, side, &y, false)?;
            }
        }
        Ok(y)
    }

    fn norm_kernel(&mut self, x: &Buf, prefix: &str, side: usize, silu: bool) -> Result<Buf> {
        ensure!(matches!(side, 64 | 128 | 256 | 512), "invalid VAE side");
        let rows = side * side;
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
        // Fixed sides are multiples of 64, each row and gamma have c words.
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
        let add = self.ops.load_function("residual_b")?;
        let _event = self.capture.begin(&self.stream, "sage.vae.residual")?;
        // SAFETY: one thread per aligned BF16 pair of inputs. The output
        // overwrites the unique y element after reading it, x is distinct.
        // Both allocations remain live on this stream until their last use.
        unsafe {
            self.stream
                .launch_builder(&add)
                .arg(x)
                .arg(&mut y)
                .launch(config(x.len() / 256, 1, 1, 256))?;
        }
        Ok(y)
    }

    fn resnet(&mut self, x: Buf, prefix: &str, side: usize) -> Result<Buf> {
        let mut y = self.norm(&x, &format!("{prefix}.residual.0"), side, true)?;
        y = self.conv(&y, &format!("{prefix}.residual.2"), side, false)?;
        y = self.norm(&y, &format!("{prefix}.residual.3"), side, true)?;
        y = self.conv(&y, &format!("{prefix}.residual.6"), side, false)?;
        let out = if x.len() != y.len() {
            let skip = self.conv(&x, &format!("{prefix}.shortcut"), side, false)?;
            self.add(&skip, y)?
        } else {
            self.add(&x, y)?
        };
        self.dump(prefix, side, &out, false)?;
        Ok(out)
    }

    fn attention(&mut self, x: Buf) -> Result<Buf> {
        ensure!(x.len() == 4096 * 384, "invalid spatial attention shape");
        let norm = self.norm(&x, "decoder.middle.1.norm", 64, false)?;
        let qkv = self.conv(&norm, "decoder.middle.1.to_qkv", 64, false)?;
        ensure!(qkv.len() == 4096 * 1152, "invalid spatial QKV");
        self.capture.stage("sage.vae.attention");
        let mut y = self.stream.alloc_zeros::<u16>(x.len())?;
        let kernel = self.ops.load_function("spatial_b")?;
        // SAFETY: 64 blocks x four full warps x 16 queries, three groups of
        // 128 output columns. The 4096x1152 QKV allocation is 4-byte aligned
        // and all packed loads start at even BF16 channels. No partial MMA
        // tiles or overlapping writes. Projection and drops share the stream.
        unsafe {
            let _event = self.capture.begin(&self.stream, "sage.vae.sdpa")?;
            self.stream
                .launch_builder(&kernel)
                .arg(&qkv)
                .arg(&mut y)
                .launch(config(64, 3, 1, 128))?;
        }
        self.dump("decoder.middle.1.proj.in", 64, &y, false)?;
        let y = self.conv(&y, "decoder.middle.1.proj", 64, false)?;
        let out = self.add(&x, y)?;
        self.dump("decoder.middle.1", 64, &out, false)?;
        Ok(out)
    }

    /// Decode channel-major latent values to interleaved RGB in Wan's native range.
    pub(super) fn decode(&mut self, z: &[f32]) -> Result<Vec<f32>> {
        self.capture.stage("sage.vae.input");
        ensure!(
            z.len() == 65_536 && z.iter().all(|v| v.is_finite()),
            "invalid VAE latent"
        );
        self.stream.context().bind_to_thread()?;
        self.trace = Trace::open()?;
        let mut input = vec![0u16; 65_536];
        for (i, pixel) in input.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            for c in 0..16 {
                pixel[c] = bf16::from_f32(z[c * 4096 + i] * STD[c] + MEAN[c]).to_bits();
            }
        }
        let mut x = self
            .capture
            .upload(&self.stream, "sage.vae.input", &input)?;
        self.dump("conv2.in", 64, &x, false)?;
        x = self.conv(&x, "conv2", 64, false)?;
        x = self.conv(&x, "decoder.conv1", 64, false)?;
        x = self.resnet(x, "decoder.middle.0", 64)?;
        x = self.attention(x)?;
        x = self.resnet(x, "decoder.middle.2", 64)?;
        let mut side = 64;
        for i in 0..15 {
            let prefix = format!("decoder.upsamples.{i}");
            if i % 4 == 3 {
                x = self.conv(&x, &format!("{prefix}.resample.1"), side, true)?;
                side *= 2;
                self.dump(&prefix, side, &x, false)?;
            } else {
                x = self.resnet(x, &prefix, side)?;
            }
        }
        x = self.norm(&x, "decoder.head.0", side, true)?;
        x = self.conv(&x, "decoder.head.2", side, false)?;
        ensure!(x.len() == 512 * 512 * 3, "invalid VAE output");
        self.capture.stage("sage.vae.output");
        let words = self.capture.download(&self.stream, "sage.vae.output", &x)?;
        if let Some(mut trace) = self.trace.take() {
            trace.write("decoder", 512, &words, false)?;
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
