use anima_loader::{Lora, Weights};
use anima_tensor::{Backend, Op};
use anyhow::{Context, Result, ensure};
use half::slice::HalfFloatSliceExt;

use std::{cell::RefCell, collections::HashMap, path::PathBuf};

#[derive(Clone)]
pub(crate) struct Matrix<T> {
    pub(crate) data: T,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}
pub(crate) type Mat<B> = Matrix<<B as Backend>::Buf>;
pub(crate) type Kv<B> = HashMap<String, (Mat<B>, Mat<B>)>;
impl<T> Matrix<T> {
    pub(crate) fn len(&self) -> usize {
        self.rows * self.cols
    }
}
struct Delta<T> {
    up: T,
    down: T,
    scale: f32,
    rank: usize,
}

#[derive(Default)]
pub(crate) struct Trace(pub Option<PathBuf>);
impl Trace {
    pub fn save(&self, key: &str, vals: &[f32]) -> Result<()> {
        if let Some(path) = &self.0 {
            std::fs::create_dir_all(path)?;
            if key.starts_with("diag/") {
                std::fs::create_dir_all(path.join("diag"))?;
            }
            std::fs::write(path.join(format!("{key}.bin")), bytemuck::cast_slice(vals))?;
        }
        Ok(())
    }
}

/// Adaptive engines defer uploading a proposed set until the old plan has
/// been released. A mixed text/DiT set still needs the base FP16 plan.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoraMode {
    Online,
    Device,
    Deferred { sage: bool },
}

pub(crate) struct Network<B: Backend> {
    pub gpu: B,
    pub plan: crate::Plan,
    pub cfg_batch: usize,
    pub dit: Weights,
    pub text: Option<Weights>,
    pub vae: Option<Weights>,
    cache: RefCell<HashMap<String, B::Buf>>,
    adapters: HashMap<String, Vec<Delta<B::Buf>>>,
    merged: HashMap<String, B::Buf>,
    pub deferred: anima_tensor::MergedDit,
    deferred_requires_base: bool,
    host: RefCell<HashMap<String, Vec<half::f16>>>,
    scratch: RefCell<Vec<half::f16>>,
    pub cpu_offload: bool,
    pub trace: Trace,
    pub stream: bool,
}
impl<B: Backend> Network<B> {
    pub fn new(
        gpu: B,
        dit: Weights,
        text: Option<Weights>,
        vae: Option<Weights>,
        stream: bool,
    ) -> Result<Self> {
        let plan = crate::PrecisionPolicy {
            mode: crate::Precision::Precise,
            ..Default::default()
        }
        .resolve(gpu.capabilities(), dit.is_quantized())?;
        let net = Self {
            cfg_batch: 1,
            plan,
            gpu,
            dit,
            text,
            vae,
            cache: RefCell::default(),
            adapters: HashMap::new(),
            merged: HashMap::new(),
            deferred: Default::default(),
            deferred_requires_base: false,
            host: RefCell::default(),
            scratch: RefCell::default(),
            cpu_offload: false,
            trace: Trace::default(),
            stream,
        };
        ensure!(
            matches!(net.dit.blocks("blocks."), 28 | 40)
                && !net
                    .dit
                    .names()
                    .any(|n| n.starts_with("anima_v2_connector."))
                && net.dit.shape("x_embedder.proj.1.weight") == Some(&[2048, 68]),
            "expected 28- or 40-block Anima with 2048 channels. The 3.8B v2 connector is unsupported"
        );
        ensure!(
            net.te().shape("model.embed_tokens.weight") == Some(&[151936, 1024])
                && net.te().blocks("model.layers.") == 28,
            "expected Qwen3 0.6B text encoder"
        );
        ensure!(
            net.dit.shape("llm_adapter.embed.weight") == Some(&[32128, 1024]),
            "missing Anima language adapter"
        );
        ensure!(
            net.decoder().shape("conv2.weight") == Some(&[16, 16, 1, 1, 1]),
            "expected Qwen Image VAE"
        );
        Ok(net)
    }
    pub fn te(&self) -> &Weights {
        self.text.as_ref().unwrap_or(&self.dit)
    }
    pub fn decoder(&self) -> &Weights {
        self.vae.as_ref().unwrap_or(&self.dit)
    }
    pub fn source(&self, name: &str) -> &Weights {
        if name.starts_with("model.") {
            self.te()
        } else if name.starts_with("decoder.") || name.starts_with("conv2.") {
            self.decoder()
        } else {
            &self.dit
        }
    }
    pub fn set_loras(&mut self, loras: Vec<Lora>, mode: LoraMode) -> Result<()> {
        let mut adapters: HashMap<String, Vec<Delta<B::Buf>>> = HashMap::new();
        let mut groups: HashMap<String, Vec<anima_loader::Layer>> = HashMap::new();
        for lora in loras {
            ensure!(
                lora.errors.is_empty() && !lora.layers.is_empty(),
                "invalid LoRA {:?}",
                lora.errors
            );
            for l in lora.layers {
                if l.scale == 0. {
                    continue;
                }
                ensure!(
                    self.source(&l.name).shape(&l.name) == Some(&[l.output, l.input])
                        && l.scale.is_finite(),
                    "incompatible LoRA target {}",
                    l.name
                );
                if mode != LoraMode::Online {
                    ensure!(
                        !self.plan.source_text_weights
                            || !(l.name.starts_with("model.")
                                || l.name.starts_with("llm_adapter.")),
                        "source text weights do not support merged text adapters"
                    );
                    groups.entry(l.name.clone()).or_default().push(l);
                    continue;
                }
                adapters.entry(l.name).or_default().push(Delta {
                    up: self.gpu.weight(&l.up)?,
                    down: self.gpu.weight(&l.down)?,
                    scale: l.scale,
                    rank: l.rank,
                });
            }
        }
        let mut deferred = HashMap::new();
        let mut merged = HashMap::new();
        for (name, layers) in groups {
            let source = self.source(&name);
            ensure!(
                source.ggml(&name).is_none()
                    && source.int8(&name)?.is_none()
                    && source.packed_fp8(&name)?.is_none(),
                "use runtime adapters to keep {name} quantized"
            );
            let mut base = Vec::new();
            base.try_reserve_exact(
                layers[0]
                    .input
                    .checked_mul(layers[0].output)
                    .context("LoRA base length overflow")?,
            )?;
            source.fill_f16(&name, &mut base)?;
            let text = name.starts_with("model.") || name.starts_with("llm_adapter.");
            let mixed = if text {
                self.plan.float_text
            } else {
                self.plan.mixed_dit
            };
            let combined = crate::merge::merge(&base, &layers, mixed)?;
            if matches!(mode, LoraMode::Deferred { .. }) {
                // Keep one immutable temporary. Only the selected precision
                // uploads it, avoiding two full sets of device projections.
                deferred.insert(name, combined);
                continue;
            }
            let weight = if text && self.plan.float_text {
                self.gpu.upload(&combined.to_f32_vec())?
            } else {
                self.gpu.weight(&combined)?
            };
            merged.insert(name, weight);
        }
        if !self.deferred.is_empty() || !deferred.is_empty() {
            self.clear_cache();
        }
        self.deferred_requires_base =
            mode == LoraMode::Deferred { sage: false } && !deferred.is_empty();
        self.deferred = deferred.into();
        self.merged = merged;
        self.adapters = adapters;
        Ok(())
    }
    pub fn merged_matrices(&self) -> usize {
        self.merged.len() + self.deferred.len()
    }
    pub fn needs_adapter_fallback(&self) -> bool {
        self.deferred_requires_base || !self.adapters.is_empty() || !self.merged.is_empty()
    }
    pub fn clear_cache(&self) {
        self.cache.borrow_mut().clear();
    }
    pub fn cached(&self, name: &str, load: impl FnOnce() -> Result<B::Buf>) -> Result<B::Buf> {
        if let Some(v) = self.cache.borrow().get(name) {
            return Ok(v.clone());
        }
        let v = load().with_context(|| format!("loading {name}"))?;
        if !self.stream {
            self.cache.borrow_mut().insert(name.to_owned(), v.clone());
        }
        Ok(v)
    }
    pub fn tensor(&self, data: &[f32], cols: usize) -> Result<Mat<B>> {
        ensure!(
            cols > 0 && data.len().is_multiple_of(cols),
            "bad tensor width {cols}"
        );
        Ok(Matrix {
            data: self.gpu.upload(data)?,
            rows: data.len() / cols,
            cols,
        })
    }
    pub fn op(&self, op: Op, args: &[&B::Buf], rows: usize, cols: usize) -> Result<Mat<B>> {
        let len = rows.checked_mul(cols).context("tensor overflow")?;
        let data = self
            .gpu
            .run(op, args, len)
            .with_context(|| format!("running {op:?}"))?;
        Ok(Matrix { data, rows, cols })
    }
    pub fn read(&self, x: &Mat<B>) -> Result<Vec<f32>> {
        self.gpu.read(&x.data, x.len())
    }
    pub fn projection_trace(&self) -> bool {
        self.trace.0.is_some()
            && std::env::var_os("ANIMA_TRACE_PROJECTIONS").is_some_and(|v| v == "1")
    }
    pub fn dump(&self, name: &str, x: &Mat<B>) -> Result<()> {
        if self.trace.0.is_some() {
            self.trace.save(name, &self.read(x)?)?;
        }
        Ok(())
    }
    pub fn dump_dit(&self, name: &str, x: &Mat<B>) -> Result<()> {
        if self.trace.0.is_some() {
            ensure!(
                x.rows.is_multiple_of(self.cfg_batch),
                "invalid traced batch"
            );
            self.trace
                .save(name, &self.gpu.read(&x.data, x.len() / self.cfg_batch)?)?;
        }
        Ok(())
    }
    pub fn unary(&self, op: Op, x: &Mat<B>) -> Result<Mat<B>> {
        self.op(op, &[&x.data], x.rows, x.cols)
    }
    pub fn rounded(&self, x: Mat<B>, enabled: bool) -> Result<Mat<B>> {
        if enabled {
            self.unary(Op::RoundF16, &x)
        } else {
            Ok(x)
        }
    }
    pub fn add(&self, x: &Mat<B>, y: &Mat<B>) -> Result<Mat<B>> {
        ensure!(
            x.cols == y.cols && x.rows == y.rows,
            "invalid residual shape"
        );
        self.op(
            Op::Add {
                width: x.len(),
                alpha: 1.,
            },
            &[&x.data, &y.data],
            x.rows,
            x.cols,
        )
    }
    pub fn vector(&self, name: &str, len: usize) -> Result<B::Buf> {
        self.cached(name, || {
            let mixed = if name.starts_with("model.") || name.starts_with("llm_adapter.") {
                self.plan.float_text && !self.plan.source_text_weights
            } else if name.starts_with("decoder.") || name.starts_with("conv2.") {
                self.plan.mixed_vae
            } else {
                self.plan.mixed_dit
            };
            let v = if mixed {
                self.source(name)
                    .f16(name)?
                    .into_iter()
                    .map(half::f16::to_f32)
                    .collect()
            } else {
                self.source(name).f32(name)?
            };
            ensure!(v.len() == len, "wrong size for {name}");
            self.gpu.upload(&v)
        })
    }
    pub fn norm(&self, x: &Mat<B>, name: &str) -> Result<Mat<B>> {
        let width = self
            .source(name)
            .shape(name)
            .and_then(|s| s.first())
            .copied()
            .with_context(|| format!("missing norm {name}"))?;
        ensure!(
            width > 0 && x.cols.is_multiple_of(width),
            "invalid norm width {width}"
        );
        let w = self.vector(name, width)?;
        let eps = if name.ends_with(".gamma") {
            1e-24
        } else {
            1e-6
        };
        self.op(Op::Rms { width, eps }, &[&x.data, &w], x.rows, x.cols)
    }
    pub fn gemm(&self, x: &Mat<B>, w: &B::Buf, n: usize) -> Result<Mat<B>> {
        self.op(
            Op::Gemm {
                m: x.rows,
                n,
                k: x.cols,
            },
            &[&x.data, w],
            x.rows,
            n,
        )
    }
    pub fn bias(&self, x: Mat<B>, prefix: &str) -> Result<Mat<B>> {
        let name = format!("{prefix}.bias");
        if self.source(&name).shape(&name).is_none() {
            return Ok(x);
        }
        let b = self.vector(&name, x.cols)?;
        self.op(
            Op::Add {
                width: x.cols,
                alpha: 1.,
            },
            &[&x.data, &b],
            x.rows,
            x.cols,
        )
    }
    fn packed_weight(&self, name: &str, raw: &[u8]) -> Result<B::Buf> {
        self.cached(name, || {
            let (pairs, rest) = raw.as_chunks::<2>();
            ensure!(rest.is_empty(), "{name}: odd packed weight length");
            let mut scratch = self.scratch.borrow_mut();
            scratch.clear();
            scratch.extend(pairs.iter().map(|&b| half::f16::from_le_bytes(b)));
            self.gpu.weight(&scratch)
        })
    }
    pub fn linear(&self, x: &Mat<B>, prefix: &str) -> Result<Mat<B>> {
        self.project(x, prefix, false)
    }
    pub fn packed_gelu(&self, x: &Mat<B>, prefix: &str) -> Result<Mat<B>> {
        self.project(x, prefix, true)
    }
    fn project(&self, x: &Mat<B>, prefix: &str, activate: bool) -> Result<Mat<B>> {
        let name = format!("{prefix}.weight");
        let src = self.source(&name);
        let &[n, k] = src
            .shape(&name)
            .with_context(|| format!("missing matrix {name}"))?
        else {
            anyhow::bail!("invalid matrix {name}")
        };
        ensure!(x.cols == k, "{name}: expected {k} features, got {}", x.cols);
        let text = name.starts_with("model.") || name.starts_with("llm_adapter.");
        let mut biased = false;
        let project_text = |w: &B::Buf, biased: &mut bool| -> Result<Mat<B>> {
            let bias = format!("{prefix}.bias");
            if src.shape(&bias).is_some() {
                let b = self.vector(&bias, n)?;
                *biased = true;
                return self.op(
                    Op::TextBiasGemm { m: x.rows, n, k },
                    &[&x.data, w, &b],
                    x.rows,
                    n,
                );
            }
            self.op(Op::TextGemm { m: x.rows, n, k }, &[&x.data, w], x.rows, n)
        };
        let dense = |w: &B::Buf| {
            if self.plan.mixed_dit && !text {
                self.op(Op::MixedGemm { m: x.rows, n, k }, &[&x.data, w], x.rows, n)
            } else {
                self.gemm(x, w, n)
            }
        };
        // Bias and online LoRA deltas must be applied before the only
        // round to FP16. Merged dense weights have already absorbed deltas.
        let compact = activate
            && self.plan.mixed_dit
            && self.plan.packed
            && !self.plan.quantized
            && prefix.ends_with(".mlp.layer1")
            && (n, k) == (8192, 2048)
            && !self.adapters.contains_key(&name)
            && src.shape(&format!("{prefix}.bias")).is_none();
        let gelu = |w: &B::Buf| self.op(Op::GemmGelu { m: x.rows, n, k }, &[&x.data, w], x.rows, n);
        // Only these dense DiT projections end in a single RoundF16. Keep
        // bias, pending deltas and every other projection on the old path.
        let try_rounded = |w: &B::Buf| -> Result<Option<Mat<B>>> {
            if activate
                || !self.plan.mixed_dit
                || self.plan.quantized
                || (n, k) != (2048, 2048)
                || !(x.rows == 2048
                    || matches!(
                        (self.cfg_batch, x.rows),
                        (1, 2304 | 4096) | (2, 4608 | 8192)
                    ))
                || !prefix.starts_with("blocks.")
                || !prefix.ends_with("_proj")
                || self.adapters.contains_key(&name)
                || src.shape(&format!("{prefix}.bias")).is_some()
            {
                return Ok(None);
            }
            let y = self.gpu.try_rounded_gemm(&x.data, w, [x.rows, n, k])?;
            Ok(y.map(|data| Matrix {
                data,
                rows: x.rows,
                cols: n,
            }))
        };
        let result = if let Some(w) = self.merged.get(&name) {
            if compact {
                return gelu(w);
            }
            if let Some(y) = try_rounded(w)? {
                return Ok(y);
            }
            if text && self.plan.float_text {
                project_text(w, &mut biased)?
            } else if self.packed_mlp(prefix) {
                self.op(Op::HalfGemm { m: x.rows, n, k }, &[&x.data, w], x.rows, n)?
            } else {
                dense(w)?
            }
        } else if let Some(ty) = src.ggml(&name) {
            let w = self.packed_weight(&name, src.raw(&name)?)?;
            self.op(
                Op::Ggml {
                    m: x.rows,
                    n,
                    k,
                    ty: ty as u32,
                },
                &[&x.data, &w],
                x.rows,
                n,
            )?
        } else if let Some(int8) = src.int8(&name)? {
            let w = self.packed_weight(&name, int8.data)?;
            let scales = self.cached(&format!("{name}:scale"), || self.gpu.upload(&int8.scales))?;
            self.op(
                Op::Int8 {
                    m: x.rows,
                    n,
                    k,
                    group: int8.group,
                },
                &[&x.data, &w, &scales],
                x.rows,
                n,
            )?
        } else if let Some(fp8) = src.packed_fp8(&name)? {
            let w = self.packed_weight(&name, fp8.data)?;
            let scales = self.cached(&format!("{name}:scale"), || self.gpu.upload(&fp8.scales))?;
            self.op(
                Op::Fp8 {
                    m: x.rows,
                    n,
                    k,
                    e5m2: fp8.e5m2,
                },
                &[&x.data, &w, &scales],
                x.rows,
                n,
            )?
        } else if text && self.plan.float_text {
            // Forge widens its stored low-precision parameters to match the FP32
            // token stream. Never round the activation before the dot product.
            let w = self.cached(&name, || {
                if let Some(data) = self.deferred.get(&name) {
                    return self.gpu.upload(&data.to_f32_vec());
                }
                if self.plan.source_text_weights {
                    if self.plan.sage
                        && self.plan.caps.compact_text_bf16
                        && let Some(bytes) = src.bf16_bytes(&name)?
                        && bytes.len().is_multiple_of(8)
                    {
                        return self.gpu.cache_text_bf16(bytes);
                    }
                    return self.gpu.upload(&src.f32(&name)?);
                }
                let mut stored = self.scratch.borrow_mut();
                src.fill_f16(&name, &mut stored)?;
                let floats = stored.to_f32_vec();
                self.gpu.upload(&floats)
            })?;
            project_text(&w, &mut biased)?
        } else {
            let w = self.cached(&name, || {
                if let Some(data) = self.deferred.get(&name) {
                    return self.gpu.weight(data);
                }
                if self.cpu_offload {
                    let mut host = self.host.borrow_mut();
                    if let Some(data) = host.get(&name) {
                        return self.gpu.weight(data);
                    }
                    let data = src.f16(&name)?;
                    let w = self.gpu.weight(&data)?;
                    host.insert(name.clone(), data);
                    Ok(w)
                } else {
                    if let Some(raw) = src.bf16_bytes(&name)?
                        && let Some(w) = self.gpu.upload_bf16(raw)?
                    {
                        return Ok(w);
                    }
                    let mut scratch = self.scratch.borrow_mut();
                    src.fill_f16(&name, &mut scratch)?;
                    self.gpu.weight(&scratch)
                }
            })?;
            if compact {
                return gelu(&w);
            }
            if let Some(y) = try_rounded(&w)? {
                return Ok(y);
            }
            if self.packed_mlp(prefix) {
                self.op(Op::HalfGemm { m: x.rows, n, k }, &[&x.data, &w], x.rows, n)?
            } else {
                dense(&w)?
            }
        };
        let mut y = if biased {
            result
        } else {
            self.bias(result, prefix)?
        };
        if let Some(layers) = self.adapters.get(&name) {
            for l in layers {
                let delta = self.gemm(&self.gemm(x, &l.down, l.rank)?, &l.up, n)?;
                y = self.op(
                    Op::Add {
                        width: y.len(),
                        alpha: l.scale,
                    },
                    &[&y.data, &delta.data],
                    x.rows,
                    n,
                )?;
            }
        }
        if activate {
            return self.unary(Op::HalfGelu, &y);
        }
        self.rounded(
            y,
            self.plan.mixed_dit && !text && !prefix.ends_with(".mlp.layer1"),
        )
    }
    pub fn packed_mlp(&self, prefix: &str) -> bool {
        self.plan.mixed_dit
            && self.plan.packed
            && !self.plan.quantized
            && prefix.ends_with(".mlp.layer2")
            && (self.adapters.is_empty()
                || !self.adapters.contains_key(&format!("{prefix}.weight")))
    }
    pub fn rotate(&self, x: &Mat<B>, freqs: &Mat<B>) -> Result<Mat<B>> {
        ensure!(
            x.rows == freqs.rows && x.cols.is_multiple_of(freqs.cols),
            "invalid RoPE dimensions"
        );
        self.op(
            if self.plan.float_text {
                Op::TextRope {
                    heads: x.cols / freqs.cols,
                    dim: freqs.cols,
                }
            } else {
                Op::Rope {
                    heads: x.cols / freqs.cols,
                    dim: freqs.cols,
                }
            },
            &[&x.data, &freqs.data],
            x.rows,
            x.cols,
        )
    }
    pub fn attention(
        &self,
        x: &Mat<B>,
        ctx: &Mat<B>,
        name: &str,
        rot: Option<(&Mat<B>, &Mat<B>)>,
        trace: bool,
        cache: Option<&mut Kv<B>>,
    ) -> Result<Mat<B>> {
        let dit = name.starts_with("blocks.");
        if dit {
            self.gpu.profile_label(if rot.is_some() {
                "dit.self.qkv"
            } else {
                "dit.cross.qkv"
            });
        }
        let dim = if name.starts_with("llm_adapter.") {
            64
        } else {
            128
        };
        let save = |key: &str, y: &Mat<B>| -> Result<()> {
            if dit && rot.is_some() {
                self.dump_dit(key, y)
            } else if dit {
                self.dump_dit(&format!("diag/{name}.{key}"), y)
            } else {
                self.dump(&format!("diag/{name}.{key}"), y)
            }
        };
        let project = |input, which, table: Option<&Mat<B>>| -> Result<Mat<B>> {
            let p = self.linear(input, &format!("{name}.{which}_proj"))?;
            if trace {
                save(&format!("{which}_proj"), &p)?;
            }
            let key = format!("{name}.{which}_norm.weight");
            if let Some(table) = table {
                if dit {
                    ensure!(
                        p.cols.is_multiple_of(dim) && table.rows == p.rows && table.cols == dim,
                        "invalid DiT RoPE dimensions"
                    );
                    let w = self.vector(&key, dim)?;
                    return self.op(
                        if self.plan.mixed_dit {
                            Op::HalfRmsRope {
                                heads: p.cols / dim,
                                dim,
                            }
                        } else {
                            Op::RmsRope {
                                heads: p.cols / dim,
                                dim,
                            }
                        },
                        &[&p.data, &w, &table.data],
                        p.rows,
                        p.cols,
                    );
                }
                return self.rotate(&self.norm(&p, &key)?, table);
            }
            self.norm(&p, &key)
        };
        let mixed = dit && self.plan.mixed_dit;
        let q = self.rounded(project(x, "q", rot.map(|pair| pair.0))?, mixed)?;
        let (k, v) = if let Some(pair) = cache.as_deref().and_then(|c| c.get(name)) {
            pair.clone()
        } else {
            let k = self.rounded(project(ctx, "k", rot.map(|pair| pair.1))?, mixed)?;
            let v = self.linear(ctx, &format!("{name}.v_proj"))?;
            if let Some(cache) = cache {
                cache.insert(name.to_owned(), (k.clone(), v.clone()));
            }
            (k, v)
        };

        if trace {
            save("rope", &q)?;
            save("key", &k)?;
            save("value", &v)?;
        }
        ensure!(
            q.cols.is_multiple_of(dim) && k.cols.is_multiple_of(dim) && k.cols == v.cols,
            "invalid attention projections"
        );
        let op = if dit && self.plan.half_attention {
            let batch = self.cfg_batch;
            ensure!(
                q.rows.is_multiple_of(batch) && k.rows.is_multiple_of(batch),
                "uneven attention batch"
            );
            Op::HalfAttention {
                batch,
                q: q.rows / batch,
                k: k.rows / batch,
                heads: q.cols / dim,
                dim,
            }
        } else if self.plan.float_text
            && (name.starts_with("model.") || name.starts_with("llm_adapter."))
        {
            Op::TextAttention {
                q: q.rows,
                k: k.rows,
                heads: q.cols / dim,
                kv: k.cols / dim,
                dim,
                causal: name.starts_with("model."),
            }
        } else {
            Op::Attention {
                q: q.rows,
                k: k.rows,
                heads: q.cols / dim,
                kv: k.cols / dim,
                dim,
                causal: name.starts_with("model."),
            }
        };
        if dit {
            self.gpu.profile_label(if rot.is_some() {
                "dit.self.attention"
            } else {
                "dit.cross.attention"
            });
        }
        let result = self.op(op, &[&q.data, &k.data, &v.data], q.rows, q.cols)?;
        if dit {
            self.gpu.profile_label("dit.attention.output");
        }
        if trace {
            save("sdpa", &result)?;
        }
        let proj = if dit { "output_proj" } else { "o_proj" };
        let out = self.linear(&result, &format!("{name}.{proj}"))?;
        if trace {
            save("attn", &out)?;
        }
        Ok(out)
    }
}
