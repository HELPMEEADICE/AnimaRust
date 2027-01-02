use anyhow::Result;
use half::f16;

pub mod profile;

/// Runtime choices are per device and never global. Unrecognized backends
/// keep the original computation path.
#[derive(Clone, Copy, Debug, Default)]
pub struct Capabilities {
    pub half_attention: bool,
    pub packed_gemm: bool,
    pub compensated: bool,
    pub native_bf16: bool,
    pub compact_text_bf16: bool,
    pub gemm: &'static str,
    pub dense_text: &'static str,
    pub packed_mlp: &'static str,
    pub attention: &'static str,
    pub mixed_attention: &'static str,
}

/// Row-major f32 unless an operand or result is explicitly marked packed.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    /// Round to IEEE binary16, widen to f32 without changing the rounded value.
    RoundF16,
    /// Convert both operands to binary16, broadcast the second operand,
    /// add and round the result back to binary16, stored as f32.
    HalfAdd { width: usize },
    /// Round input, compute exact GELU, return packed FP16.
    HalfGelu,
    /// FP32 X rounded to FP16, packed FP16 W, FP32 accumulation.
    /// Round X @ W.T to FP16 before exact GELU, then return packed FP16.
    GemmGelu { m: usize, n: usize, k: usize },
    /// X and W packed FP16, FP32 accumulation and output.
    HalfGemm { m: usize, n: usize, k: usize },
    /// Equal-head noncausal tiled SDPA with low precision multiplicands.
    HalfAttention {
        batch: usize,
        q: usize,
        k: usize,
        heads: usize,
        dim: usize,
    },
    /// Same tile as Im2Col, stored as packed FP16 for HalfGemm.
    HalfIm2Col {
        h: usize,
        w: usize,
        c: usize,
        factor: usize,
        offset: usize,
    },
    /// X and W are both FP32, with FP32 output (Forge text encoder).
    TextGemm { m: usize, n: usize, k: usize },
    /// FP32 X @ W.T with an FP32 bias of length n in the epilogue.
    TextBiasGemm { m: usize, n: usize, k: usize },
    /// Dense mixed DiT projection. Same storage and bounds as Gemm, but
    /// permits the mixed model's measured K partition instead of Precise.
    MixedGemm { m: usize, n: usize, k: usize },
    /// X[m,k] @ W[n,k].T
    Gemm { m: usize, n: usize, k: usize },
    /// X, GGML blocks as raw pairs of bytes (Q8_0 or K-quants).
    Ggml {
        m: usize,
        n: usize,
        k: usize,
        ty: u32,
    },
    /// X, packed signed int8 weights (two bytes per half), row scales.
    Int8 {
        m: usize,
        n: usize,
        k: usize,
        group: usize,
    },
    /// X, byte-packed E4M3FN or E5M2 weights, FP32 row scales.
    Fp8 {
        m: usize,
        n: usize,
        k: usize,
        e5m2: bool,
    },
    /// X + alpha * Y[i % width]
    Add { width: usize, alpha: f32 },
    /// X + Y * Z[2*width+i%width]
    Gate { width: usize },
    /// X * sigmoid(X)
    Silu,
    /// X * sigmoid(X) * Y
    Swiglu,
    /// Exact Gaussian error linear unit
    Gelu,
    /// rmsnorm(X) * Y, contiguous width, epsilon inside sqrt
    Rms { width: usize, eps: f32 },
    /// Layer norm X, eps=1e-6, then *(1+Y[width..]) + Y[..width]
    Ada { width: usize },
    /// Mixed DiT rounds (1+scale) to half. Final norm also has a half input/output.
    HalfAda { width: usize, final_layer: bool },
    /// X[seq,heads,dim] rotate_half (split halves), Y[seq,dim] = cat(cos,sin)
    Rope { heads: usize, dim: usize },
    /// Forge eager split-half Qwen rotation, with two separately rounded products.
    TextRope { heads: usize, dim: usize },
    /// DiT self-attention, RMSNorm (eps 1e-6) followed by split-half rotation.
    /// Inputs are the projection, per-head scale, and per-token rotary table.
    RmsRope { heads: usize, dim: usize },
    /// Round RMS-scaled channels to half before split-half rotation.
    HalfRmsRope { heads: usize, dim: usize },
    /// Q,K,V [seq, heads, dim], GQA k/v heads=kv, scale=1/sqrt(dim)
    Attention {
        q: usize,
        k: usize,
        heads: usize,
        kv: usize,
        dim: usize,
        causal: bool,
    },
    /// Forge FP32 text attention. Long causal GQA uses compensated products where supported.
    TextAttention {
        q: usize,
        k: usize,
        heads: usize,
        kv: usize,
        dim: usize,
        causal: bool,
    },
    /// X[h,w,c] nearest upsample by factor (1 or 2) then 3x3 im2col padding=1.
    /// Return [h*factor,w*factor,3,3,c] in row-major order.
    Im2Col {
        h: usize,
        w: usize,
        c: usize,
        factor: usize,
        offset: usize,
    },
    /// X[rows,stride] -> X[:,start..start+width]
    Slice {
        stride: usize,
        start: usize,
        width: usize,
    },
}

/// Immutable per-engine FP16 temporaries after merging all requested LoRAs.
/// BF16 projections cast these once at upload, never between adapters.
pub type MergedDit = std::sync::Arc<std::collections::HashMap<String, Vec<f16>>>;

/// Supported SM89 image geometries, in output pixels. This bounds PTX
/// indexing, RoPE, Lt matrix extents and the decoder's final spatial tile.
/// Extending the list requires rechecking those limits independently.
pub const fn supported_sage_size(width: usize, height: usize) -> bool {
    matches!(
        (width, height),
        (512, 512) | (768, 768) | (1024, 1024) | (832, 1216) | (1216, 832)
    )
}

#[test]
fn sage_size_checks_both_dimensions() {
    for (w, h) in [
        (512, 512),
        (768, 768),
        (1024, 1024),
        (832, 1216),
        (1216, 832),
    ] {
        assert!(supported_sage_size(w, h));
        assert!(!supported_sage_size(w / 2, h * 2));
    }
    assert!(!supported_sage_size(usize::MAX, usize::MAX));
}

/// Per-engine BF16 DiT and VAE implementation. A new image starts with
/// prepare_image(), even when conditioning came from the text cache.
/// The pipeline owns its device resources and never borrows host inputs
/// beyond the call that supplied them.
pub trait SagePipeline<Buffer = ()> {
    /// Atomically replace all derived projection weights, including on unload.
    /// The next prediction requires prepare() with new conditioning.
    fn replace_merged(&mut self, weights: MergedDit);
    /// Two full row-major FP32 conditioning tensors in positive, negative order.
    fn prepare(&mut self, positive: &[f32], negative: &[f32]) -> Result<()>;
    /// Try binding two device-resident FP32 conditions on the owning stream.
    /// False requests the original host handoff. Errors must not fall back.
    fn prepare_device(
        &mut self,
        _positive: &Buffer,
        _negative: &Buffer,
        _width: usize,
        _height: usize,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Bind a request geometry in output pixels. Older implementations
    /// support the original square profile only.
    fn prepare_image(
        &mut self,
        positive: &[f32],
        negative: &[f32],
        width: usize,
        height: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            (width, height) == (512, 512),
            "Sage pipeline requires 512x512"
        );
        self.prepare(positive, negative)
    }
    /// Return positive and negative velocities, in that order, before CFG.
    fn predict(
        &mut self,
        latent: &[f32],
        t: f32,
        trace: Option<&std::path::Path>,
    ) -> Result<[Vec<f32>; 2]>;
    /// End a request's predictions, including on cancellation. When releasing
    /// request storage, return the pre-release resident bytes for peak tracking.
    /// Idempotent. Further predictions require new conditioning.
    fn finish_denoise(&mut self) -> Option<u64> {
        None
    }
    /// One NCHW FP32 latent to an unclamped HWC FP32 image.
    fn decode(&mut self, z: &[f32]) -> Result<Vec<f32>>;
    /// Decode at an explicit output size, independent of the last request.
    fn decode_image(&mut self, z: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        anyhow::ensure!(
            (width, height) == (512, 512),
            "Sage decoder requires 512x512"
        );
        self.decode(z)
    }
    /// Persistent allocations outside Backend::memory(), excluding temporaries.
    fn resident_bytes(&self) -> u64;
}

/// Optional per-image counters. Only the additional mixed-precision
/// Vulkan routes count here, never the existing 512x512 fast paths.
#[derive(Clone, Copy, Debug, Default)]
pub struct VulkanLargeEpilogues {
    pub round128: [u32; 4],
    pub gelu128: [u32; 4],
}

impl VulkanLargeEpilogues {
    /// B1 and B2 matrix rows, independent of the physical image layout.
    pub const ROWS: [usize; 4] = [2304, 4096, 4608, 8192];

    /// Only measured square patch grids and actual B1/B2 branch counts.
    /// M alone cannot distinguish 768x768 from e.g. 512x1152.
    pub fn request_rows(width: usize, height: usize, batch: usize) -> Option<usize> {
        match (width, height, batch) {
            (768, 768, 1 | 2) => Some(2304 * batch),
            (1024, 1024, 1 | 2) => Some(4096 * batch),
            _ => None,
        }
    }
}

pub trait Backend {
    type Buf: Clone;
    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }
    /// Optional hint after the engine has resolved a dense FP16 DiT request.
    /// The dimensions are output pixels. The batch is the actual CFG packing.
    fn begin_mixed_dit(&self, _width: usize, _height: usize, _batch: usize) {}
    /// End the current hint and drain per-image dispatch counters.
    /// None means that the corresponding device route is disabled.
    fn take_vulkan_large_epilogues(&self) -> Option<VulkanLargeEpilogues> {
        None
    }
    /// Use the exact immutable catalogs opened and checked by the engine.
    /// Clones retain both mappings when switching between precision plans.
    fn sage_pipeline(
        &self,
        _model: &anima_loader::Weights,
        _vae: &anima_loader::Weights,
    ) -> Result<Box<dyn SagePipeline<Self::Buf>>> {
        anyhow::bail!("this backend does not support the BF16 SageAttention pipeline")
    }
    fn device_name(&self) -> String {
        "unknown".into()
    }
    /// Attribute subsequent work to this model stage when profiling is enabled.
    fn profile_label(&self, _stage: &'static str) {}
    /// Free device memory when available, otherwise the local heap size.
    fn available_bytes(&self) -> Option<u64> {
        None
    }
    fn upload(&self, data: &[f32]) -> Result<Self::Buf>;
    /// Exact BF16 source bytes for the weight operand of TextGemm or
    /// TextBiasGemm. The backend must widen to FP32 before multiplication.
    fn cache_text_bf16(&self, _bytes: &[u8]) -> Result<Self::Buf> {
        anyhow::bail!("compact BF16 text cache unavailable")
    }
    /// Static text rotary table, row-major [length, dim], cosine then sine.
    /// Devices can replace host table construction with their native math.
    fn text_rope(&self, length: usize, dim: usize, theta: f32) -> Result<Self::Buf> {
        let count = rotary_size(length, dim, theta)?;
        let mut table = vec![0.; count];
        for (pos, row) in table.chunks_exact_mut(dim).enumerate() {
            for i in 0..dim / 2 {
                let phase = pos as f32 * (1. / theta.powf((2 * i) as f32 / dim as f32));
                (row[i + dim / 2], row[i]) = phase.sin_cos();
            }
        }
        self.upload(&table)
    }
    /// Return cosines followed by sines per row for a table of angles.
    fn spatial_angles(&self, phases: &[f32]) -> Result<Self::Buf> {
        let table = spatial_table(phases)?;
        self.upload(&table)
    }
    /// Coefficients [state, denoised, history] for adjacent positive sigmas.
    /// None selects the sampler's host math on this backend.
    fn dpm_coefficients(&self, _grid: &[f32]) -> Result<Option<Vec<[f32; 3]>>> {
        Ok(None)
    }
    /// Cosmos sinusoidal time input, before either modulation branch.
    fn time_features(&self, t: f32) -> Result<Self::Buf> {
        anyhow::ensure!(t.is_finite(), "invalid time");
        let mut emb = vec![0.; 2048];
        for i in 0..1024 {
            let angle = t * (-10000f32.ln() * i as f32 / 1024.).exp();
            (emb[i + 1024], emb[i]) = angle.sin_cos();
        }
        self.upload(&emb)
    }
    fn weight(&self, data: &[f16]) -> Result<Self::Buf>;
    fn read(&self, buf: &Self::Buf, len: usize) -> Result<Vec<f32>>;
    fn run(&self, op: Op, args: &[&Self::Buf], len: usize) -> Result<Self::Buf>;
    /// Optional fusion of MixedGemm [m,n,k] followed by RoundF16. Return
    /// widened FP32 values with both operations' original rounding points.
    /// None keeps the caller's ordinary projection and separate rounding.
    fn try_rounded_gemm(
        &self,
        _x: &Self::Buf,
        _weight: &Self::Buf,
        _shape: [usize; 3],
    ) -> Result<Option<Self::Buf>> {
        Ok(None)
    }
    fn concat(&self, chunks: &[(&Self::Buf, usize)]) -> Result<Self::Buf>;
    fn sync(&self) -> Result<()>;
    /// Finish pending work and relinquish reusable idle allocations, if present.
    fn trim(&self) -> Result<()> {
        self.sync()
    }
    /// Native BF16 file upload. Backends can convert to half inside the device.
    fn upload_bf16(&self, _bytes: &[u8]) -> Result<Option<Self::Buf>> {
        Ok(None)
    }
    /// Currently allocated and high-water bytes tracked by the runtime.
    fn memory(&self) -> (u64, u64);
}

pub fn spatial_table(phases: &[f32]) -> Result<Vec<f32>> {
    anyhow::ensure!(
        !phases.is_empty()
            && phases.len().is_multiple_of(64)
            && phases.len() <= i32::MAX as usize / 2,
        "invalid phase table"
    );
    let mut table = vec![0.; phases.len() * 2];
    for (row, angles) in table
        .as_chunks_mut::<128>()
        .0
        .iter_mut()
        .zip(phases.as_chunks::<64>().0)
    {
        for (i, angle) in angles.iter().enumerate() {
            (row[i + 64], row[i]) = angle.sin_cos();
        }
    }
    Ok(table)
}

pub fn rotary_size(length: usize, dim: usize, theta: f32) -> Result<usize> {
    anyhow::ensure!(
        theta.is_finite() && theta >= 1. && dim.is_multiple_of(2),
        "invalid rotary parameters"
    );
    length
        .checked_mul(dim)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| anyhow::anyhow!("invalid rotary dimensions {length}x{dim}"))
}

impl Op {
    /// Reject malformed commands before entering driver code. Sizes are element
    /// counts. A true flag means packed half. Shaders use signed 32-bit offsets.
    pub fn validate(&self, inputs: &[(usize, bool)], len: usize) -> Result<()> {
        use Op::*;
        use anyhow::ensure;
        let limit = i32::MAX as usize;
        ensure!(len > 0 && len <= limit, "invalid output size {len}");
        let product = |dims: &[usize]| -> Result<usize> {
            dims.iter().try_fold(1usize, |a, &b| {
                a.checked_mul(b)
                    .filter(|&x| x > 0 && x <= limit)
                    .ok_or_else(|| anyhow::anyhow!("invalid dimensions {dims:?}"))
            })
        };
        let (sizes, count) = match *self {
            TextBiasGemm { m, n, k } => {
                ensure!(
                    len == product(&[m, n])?,
                    "biased matrix output shape mismatch"
                );
                ([product(&[m, k])?, product(&[n, k])?, n], 3)
            }
            TextGemm { m, n, k }
            | HalfGemm { m, n, k }
            | MixedGemm { m, n, k }
            | GemmGelu { m, n, k }
            | Gemm { m, n, k } => {
                ensure!(len == product(&[m, n])?, "matrix output shape mismatch");
                if matches!(self, GemmGelu { .. }) {
                    ensure!(len.is_multiple_of(2), "packed GELU needs complete pairs");
                }
                ([product(&[m, k])?, product(&[n, k])?, 0], 2)
            }
            Ggml { m, n, k, ty } => {
                let (block, words) = match ty {
                    8 => (32, 17),
                    12 => (256, 72),
                    13 => (256, 88),
                    14 => (256, 105),
                    _ => anyhow::bail!("unsupported GGML type {ty}"),
                };
                ensure!(
                    len == product(&[m, n])? && k.is_multiple_of(block),
                    "invalid GGML dimensions"
                );
                ([product(&[m, k])?, product(&[n, k])? / block * words, 0], 2)
            }
            Fp8 { m, n, k, .. } => {
                ensure!(
                    len == product(&[m, n])? && k.is_multiple_of(2),
                    "invalid FP8 dimensions"
                );
                ([product(&[m, k])?, product(&[n, k])? / 2, n], 3)
            }
            Int8 { m, n, k, group } => {
                ensure!(
                    len == product(&[m, n])?
                        && k.is_multiple_of(2)
                        && (group == 0 || (group == 256 && k.is_multiple_of(256))),
                    "invalid int8 dimensions"
                );
                ([product(&[m, k])?, product(&[n, k])? / 2, n], 3)
            }
            HalfAdd { width } => {
                ensure!(
                    width > 0 && len.is_multiple_of(width),
                    "invalid FP16 broadcast"
                );
                ([len, width, 0], 2)
            }
            Add { width, alpha } => {
                ensure!(
                    width > 0 && len.is_multiple_of(width) && alpha.is_finite(),
                    "invalid broadcast"
                );
                ([len, width, 0], 2)
            }
            Gate { width } => {
                ensure!(width > 0 && len.is_multiple_of(width), "invalid gate");
                ([len, len, product(&[3, width])?], 3)
            }
            HalfGelu => {
                ensure!(len.is_multiple_of(2), "packed GELU needs complete pairs");
                ([len, 0, 0], 1)
            }
            Silu | Gelu | RoundF16 => ([len, 0, 0], 1),
            Swiglu => ([len, len, 0], 2),
            Rms { width, eps } => {
                ensure!(
                    width > 0 && len.is_multiple_of(width) && eps.is_finite() && eps >= 0.,
                    "invalid rmsnorm"
                );
                ([len, width, 0], 2)
            }
            Ada { width } | HalfAda { width, .. } => {
                ensure!(width > 0 && len.is_multiple_of(width), "invalid layer norm");
                ([len, product(&[2, width])?, 0], 2)
            }
            RmsRope { heads, dim } | HalfRmsRope { heads, dim } => {
                ensure!(
                    dim == 128 && len.is_multiple_of(product(&[heads, dim])?),
                    "invalid DiT rotary shape"
                );
                ([len, dim, len / heads], 3)
            }
            Rope { heads, dim } | TextRope { heads, dim } => {
                ensure!(
                    dim.is_multiple_of(2) && len.is_multiple_of(product(&[heads, dim])?),
                    "invalid rotary embedding"
                );
                ([len, len / heads, 0], 2)
            }
            HalfAttention {
                batch,
                q,
                k,
                heads,
                dim,
            } => {
                ensure!(
                    matches!(batch, 1 | 2)
                        && matches!(dim, 64 | 128)
                        && len == product(&[batch, q, heads, dim])?,
                    "invalid mixed attention shape"
                );
                let v = product(&[batch, k, heads, dim])?;
                ([len, v, v], 3)
            }
            TextAttention {
                q,
                k,
                heads,
                kv,
                dim,
                causal,
            }
            | Attention {
                q,
                k,
                heads,
                kv,
                dim,
                causal,
            } => {
                ensure!(
                    len == product(&[q, heads, dim])?
                        && kv > 0
                        && heads.is_multiple_of(kv)
                        && (!causal || q == k),
                    "invalid attention shape"
                );
                let v = product(&[k, kv, dim])?;
                ([len, v, v], 3)
            }
            HalfIm2Col {
                h,
                w,
                c,
                factor,
                offset,
            }
            | Im2Col {
                h,
                w,
                c,
                factor,
                offset,
            } => {
                ensure!(
                    !matches!(self, HalfIm2Col { .. }) || c.is_multiple_of(2),
                    "packed im2col needs complete channel pairs"
                );
                let pix = product(&[h, w, factor, factor])?;
                let patch = product(&[9, c])?;
                ensure!(
                    (1..=2).contains(&factor)
                        && len.is_multiple_of(patch)
                        && offset < pix
                        && len / patch <= pix - offset,
                    "invalid convolution tile"
                );
                ([product(&[h, w, c])?, 0, 0], 1)
            }
            Slice {
                stride,
                start,
                width,
            } => {
                ensure!(
                    width > 0
                        && start < stride
                        && width <= stride - start
                        && len.is_multiple_of(width),
                    "invalid row slice"
                );
                ([product(&[len / width, stride])?, 0, 0], 1)
            }
        };
        ensure!(inputs.len() == count, "wrong operand count for {self:?}");
        for (i, &(size, half)) in inputs.iter().enumerate() {
            ensure!(
                size >= sizes[i]
                    && half
                        == (matches!(self, HalfGemm { .. })
                            || matches!(
                                self,
                                Gemm { .. }
                                    | MixedGemm { .. }
                                    | GemmGelu { .. }
                                    | Int8 { .. }
                                    | Fp8 { .. }
                                    | Ggml { .. }
                            ) && i == 1),
                "operand {i} size/type mismatch for {self:?}, expected at least {} elements, got {size}",
                sizes[i]
            );
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotary_bounds() {
        assert_eq!(rotary_size(2, 128, 1e4).unwrap(), 256);
        assert!(rotary_size(1, 3, 1e4).is_err());
        assert!(rotary_size(0, 32, 1e4).is_err());
        assert!(rotary_size(1, 2, f32::NAN).is_err());
        assert!(rotary_size(usize::MAX, 128, 1e4).is_err());
        assert!(spatial_table(&[0.; 63]).is_err());
        let op = Op::RmsRope { heads: 2, dim: 128 };
        assert!(
            op.validate(&[(512, false), (128, false), (256, false)], 512)
                .is_ok()
        );
        assert!(
            op.validate(&[(512, false), (128, false), (128, false)], 512)
                .is_err()
        );
        assert!(
            op.validate(&[(512, false), (128, true), (256, false)], 512)
                .is_err()
        );
    }
    #[test]
    fn mixed_projection_bounds() {
        let op = Op::MixedGemm { m: 2, n: 3, k: 4 };
        assert!(op.validate(&[(8, false), (12, true)], 6).is_ok());
        for bad in [
            [(8, false), (11, true)],
            [(8, true), (12, true)],
            [(7, false), (12, true)],
        ] {
            assert!(op.validate(&bad, 6).is_err());
        }
        assert!(
            Op::MixedGemm {
                m: 2,
                n: 3,
                k: usize::MAX
            }
            .validate(&[], 6)
            .is_err()
        );
    }

    #[test]
    fn gemm_gelu_bounds() {
        let op = Op::GemmGelu { m: 2, n: 3, k: 4 };
        let valid = [(8, false), (12, true)];
        assert!(op.validate(&valid, 6).is_ok());
        assert!(op.validate(&valid, 4).is_err());
        assert!(op.validate(&valid[..1], 6).is_err());
        for bad in [
            [(8, true), (12, true)],
            [(8, false), (12, false)],
            [(7, false), (12, true)],
            [(8, false), (11, true)],
        ] {
            assert!(op.validate(&bad, 6).is_err());
        }
        assert!(
            Op::GemmGelu { m: 1, n: 3, k: 4 }
                .validate(&valid, 3)
                .is_err()
        );
        for k in [0, i32::MAX as usize, usize::MAX] {
            assert!(
                Op::GemmGelu { m: 2, n: 3, k }
                    .validate(&[(usize::MAX, false), (usize::MAX, true)], 6)
                    .is_err()
            );
        }
    }
    #[test]
    fn text_attention_bounds() {
        let gqa = |q, k, kv| Op::TextAttention {
            q,
            k,
            heads: 16,
            kv,
            dim: 128,
            causal: true,
        };
        let inputs = [(131072, false), (65536, false), (65536, false)];
        assert!(gqa(64, 64, 8).validate(&inputs, 131072).is_ok());
        for op in [
            gqa(64, 64, 0),
            gqa(64, 64, 3),
            gqa(64, 32, 8),
            gqa(usize::MAX, usize::MAX, 8),
        ] {
            assert!(op.validate(&inputs, 131072).is_err());
        }
        assert!(
            gqa(64, 64, 8)
                .validate(&[(131072, false), (65535, false), (65536, false)], 131072)
                .is_err()
        );
    }
    #[test]
    fn mixed_bounds() {
        let gemm = Op::HalfGemm { m: 2, n: 3, k: 4 };
        assert!(gemm.validate(&[(8, true), (12, true)], 6).is_ok());
        assert!(gemm.validate(&[(8, false), (12, true)], 6).is_err());
        let a = Op::HalfAttention {
            batch: 1,
            q: 3,
            k: 5,
            heads: 2,
            dim: 128,
        };
        assert!(
            a.validate(&[(768, false), (1280, false), (1280, false)], 768)
                .is_ok()
        );
        assert!(
            a.validate(&[(768, false), (1279, false), (1280, false)], 768)
                .is_err()
        );
        assert!(
            Op::HalfAttention {
                batch: 1,
                q: 1,
                k: usize::MAX,
                heads: 2,
                dim: 128
            }
            .validate(&[], 256)
            .is_err()
        );
        for width in [0, 3, usize::MAX] {
            assert!(
                Op::HalfAdd { width }
                    .validate(&[(8, false), (width, false)], 8)
                    .is_err()
            );
        }
        assert!(
            Op::HalfAdd { width: 4 }
                .validate(&[(8, false), (3, false)], 8)
                .is_err()
        );
        assert!(Op::HalfGelu.validate(&[(5, false)], 5).is_err());
        let batched = |batch| Op::HalfAttention {
            batch,
            q: 3,
            k: 5,
            heads: 2,
            dim: 128,
        };
        let inputs = [(1536, false), (2560, false), (2560, false)];
        assert!(batched(2).validate(&inputs, 1536).is_ok());
        assert!(batched(2).validate(&inputs, 768).is_err());
        assert!(
            batched(2)
                .validate(&[(1536, false), (2560, false), (1280, false)], 1536)
                .is_err()
        );
        let triple = [(2304, false), (3840, false), (3840, false)];
        assert!(batched(3).validate(&triple, 2304).is_err());
        assert!(batched(usize::MAX).validate(&inputs, 1536).is_err());
        let rms = Op::HalfRmsRope { heads: 2, dim: 128 };
        assert!(
            rms.validate(&[(512, false), (128, false), (256, false)], 512)
                .is_ok()
        );
        assert!(
            rms.validate(&[(512, false), (128, false), (255, false)], 512)
                .is_err()
        );
        for (c, offset) in [(3, 0), (4, 1), (usize::MAX, 0)] {
            assert!(
                Op::HalfIm2Col {
                    h: 1,
                    w: 1,
                    c,
                    factor: 1,
                    offset
                }
                .validate(&[(4, false)], 36)
                .is_err()
            );
        }
    }
    #[test]
    fn rejects_bad_buffers() {
        let fp8 = Op::Fp8 {
            m: 3,
            n: 4,
            k: 2,
            e5m2: false,
        };
        assert!(
            fp8.validate(&[(6, false), (4, true), (4, false)], 12)
                .is_ok()
        );
        assert!(
            fp8.validate(&[(6, false), (4, true), (3, false)], 12)
                .is_err()
        );
        assert!(
            fp8.validate(&[(6, false), (4, false), (4, false)], 12)
                .is_err()
        );
        let op = Op::Gemm { m: 3, n: 4, k: 2 };
        assert!(op.validate(&[(6, false), (8, true)], 12).is_ok());
        assert!(op.validate(&[(5, false), (8, true)], 12).is_err());
        assert!(op.validate(&[(6, false), (8, false)], 12).is_err());
        assert!(
            Op::Gemm {
                m: usize::MAX,
                n: 4,
                k: 2
            }
            .validate(&[], 1)
            .is_err()
        );
    }
}
