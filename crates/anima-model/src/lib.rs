//! Rust-native prompt to RGB inference. One engine owns one backend and its
//! weight/conditioning caches. Keep the input files immutable while mapped.
pub use anima_sampler::{Sampler, Scheduler};
mod dit;
mod precision;
pub use precision::{Attention, Plan, Precision, PrecisionPolicy};
mod merge;
mod network;
pub mod prompt;
mod text;
mod vae;

use anima_loader::{Weights, load_lora};
use anima_sampler::{CpuRng, NvRng};
use anima_tensor::{Backend, SagePipeline};
use anyhow::{Context, Result, ensure};
use network::{LoraMode, Mat, Network};
use prompt::Tokenizers;
use std::{
    fs::File,
    io::BufWriter,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Memory {
    #[default]
    Auto,
    High,
    Normal,
    Low,
    CpuOffload,
}
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    pub negative: String,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    pub shift: f32,
    pub sampler: Sampler,
    pub scheduler: Scheduler,
    pub seed: u64,
    pub nv_rng: bool,
    pub noise: Option<Vec<f32>>,
    pub trace: Option<PathBuf>,
}
impl Default for Request {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative: String::new(),
            width: 512,
            height: 512,
            steps: 20,
            cfg: 4.,
            seed: 1,
            shift: 1.,
            sampler: Sampler::Euler,
            scheduler: Scheduler::Uniform,
            nv_rng: false,
            noise: None,
            trace: None,
        }
    }
}
#[derive(Debug)]
pub struct Stats {
    /// Number of conditions evaluated together by one DiT pass.
    pub cfg_batch: usize,
    pub text: Duration,
    pub denoise: Duration,
    pub decode: Duration,
    pub live: u64,
    pub peak: u64,
}
pub struct Image {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub stats: Stats,
}
impl Image {
    pub fn save(&self, path: &Path, metadata: &str) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut encoder = png::Encoder::new(
            BufWriter::new(File::create(path)?),
            self.width as u32,
            self.height as u32,
        );
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.add_itxt_chunk("parameters".into(), metadata.into())?;
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&self.rgb)?;
        writer.finish()?;
        Ok(())
    }
}
#[derive(Debug)]
pub struct AdapterReport {
    pub path: PathBuf,
    pub matched: usize,
    pub unmatched: Vec<String>,
    pub errors: Vec<String>,
}
/// The two plans share only immutable source mappings. The active plan
/// owns all device weights, conditioning and request-specific K/V buffers.
struct AdaptiveSage {
    base: Plan,
    mixed: Plan,
    // Snapshot before the engine allocates device weights. Rechecking free
    // memory after loading them would oscillate between plans on each image.
    initial_free: Option<u64>,
    prepared: Option<PreparedRequest>,
}

impl AdaptiveSage {
    fn geometry(&self, w: usize, h: usize, merged: bool) -> Option<&'static str> {
        if (w, h) == (512, 512) {
            None
        } else if !anima_tensor::supported_sage_size(w, h) {
            Some("unsupported Auto Sage image size")
        } else if self.mixed.dit_blocks != Some(28) || merged {
            Some("large Auto Sage requires 28 blocks without LoRA")
        } else if self.initial_free.is_none_or(|n| n < 12 << 30) {
            Some("large Auto Sage requires 12 GiB free at engine creation")
        } else {
            None
        }
    }

    fn reuse(&mut self, input: ComponentInput<'_>) -> bool {
        // An unrelated component call starts fresh. Do not let a later
        // operation accidentally resume an earlier request's selection.
        self.prepared.take_if(|req| !req.matches(input));
        self.prepared.is_some()
    }
}

// Keeps only keys needed by standalone calls. Precision was already resolved
// against the complete request, including its CFG, sampler and adapters.
struct PreparedRequest {
    prompt: String,
    negative: String,
    size: (usize, usize),
}

enum ComponentInput<'a> {
    Prompts(&'a str, &'a str),
    Latent(usize, usize),
}

impl PreparedRequest {
    fn new(req: &Request) -> Self {
        Self {
            prompt: req.prompt.clone(),
            negative: req.negative.clone(),
            size: (req.width, req.height),
        }
    }

    fn matches(&self, input: ComponentInput<'_>) -> bool {
        match input {
            ComponentInput::Prompts(p, n) => self.prompt == p && self.negative == n,
            ComponentInput::Latent(w, h) => self.size == (w, h),
        }
    }
}

// Limit sharing to the ten dense projections actually used by the SM89
// block. The loader separately checks the index, target shape and rank.
fn sage_lora_target(key: &str) -> bool {
    let Some((index, suffix)) = key.strip_prefix("blocks.").and_then(|k| k.split_once('.')) else {
        return false;
    };
    index.parse::<usize>().is_ok()
        && matches!(
            suffix,
            "self_attn.q_proj.weight"
                | "self_attn.k_proj.weight"
                | "self_attn.v_proj.weight"
                | "self_attn.output_proj.weight"
                | "cross_attn.q_proj.weight"
                | "cross_attn.k_proj.weight"
                | "cross_attn.v_proj.weight"
                | "cross_attn.output_proj.weight"
                | "mlp.layer1.weight"
                | "mlp.layer2.weight"
        )
}

#[test]
fn only_dense_dit_projections_accept_sage_lora() {
    for key in [
        "blocks.0.cross_attn.q_proj.weight",
        "blocks.39.mlp.layer2.weight",
    ] {
        assert!(sage_lora_target(key));
    }
    for key in [
        "llm_adapter.blocks.0.self_attn.k_proj.weight",
        "blocks.0.mlp.layer1.bias",
        "blocks.2.adaln_modulation_mlp.1.weight",
        "blocks.0.self_attn.q_norm.weight",
        "blocks.x.mlp.layer1.weight",
        "model.layers.0.self_attn.k_proj.weight",
    ] {
        assert!(!sage_lora_target(key));
    }
}

pub struct Engine<B: Backend> {
    vulkan_image: precision::VulkanImage,
    adaptive: Option<AdaptiveSage>,
    // Drop backend-specific resources before releasing their owning backend.
    sage: Option<Box<dyn SagePipeline<B::Buf>>>,
    net: Network<B>,
    tokenizers: Tokenizers,
    memory: Memory,
    conditions: Vec<(String, Mat<B>)>,
    condition_cache_hits: usize,
}
impl<B: Backend> Engine<B> {
    pub fn open(
        gpu: B,
        model: &Path,
        text: Option<&Path>,
        vae: Option<&Path>,
        memory: Memory,
    ) -> Result<Self> {
        Self::open_with_precision(gpu, model, text, vae, memory, PrecisionPolicy::default())
    }
    pub fn open_with_precision(
        gpu: B,
        model: &Path,
        text: Option<&Path>,
        vae: Option<&Path>,
        memory: Memory,
        policy: PrecisionPolicy,
    ) -> Result<Self> {
        let mut net = Network::new(
            gpu,
            Weights::open(model)?,
            text.map(Weights::open).transpose()?,
            vae.map(Weights::open).transpose()?,
            matches!(memory, Memory::Low | Memory::CpuOffload),
        )?;
        net.plan = policy.resolve(net.gpu.capabilities(), net.dit.is_quantized())?;
        let depth = net.dit.blocks("blocks.");
        net.plan.dit_blocks = Some(depth);
        let memory = if memory == Memory::Auto {
            let gib = 1u64 << 30;
            let target = u64::from(net.plan.float_text)
                + match depth {
                    28 => 7,
                    40 => 9,
                    _ => 11,
                };
            match net.gpu.available_bytes() {
                Some(free) if free < (target - 2) * gib => Memory::CpuOffload,
                Some(free) if free < target * gib => Memory::Normal,
                _ => Memory::High,
            }
        } else {
            memory
        };
        net.cpu_offload = memory == Memory::CpuOffload;
        net.stream = matches!(memory, Memory::Low | Memory::CpuOffload);
        let adaptive = if policy.mode == Precision::Auto
            && policy.attention == Attention::Auto
            && policy.dit.unwrap_or_default() == Precision::Auto
            && policy.text.unwrap_or_default() == Precision::Auto
            && policy.vae.unwrap_or_default() == Precision::Auto
        {
            let reason = if !net.plan.caps.native_bf16 {
                Some("SM89 Sage unavailable on this backend or device")
            } else if policy.serial_cfg {
                Some("Sage requires batched CFG")
            } else if memory != Memory::High {
                Some("Sage requires high memory mode")
            } else if net.dit.dense_bf16_dit_blocks().is_none()
                || net.plan.quantized
                || net.te().is_quantized()
                || net.decoder().is_quantized()
                || ![&net.dit, net.te(), net.decoder()].into_iter().all(|w| {
                    w.names()
                        .all(|key| matches!(w.bf16_bytes(key), Ok(Some(_))))
                })
                || net.dit.names().any(unsupported_sage_bias)
            {
                Some("Sage requires dense BF16 components and 28 or 40 complete Anima blocks")
            } else {
                None
            };
            net.plan.auto_fallback = reason;
            if reason.is_some() {
                None
            } else {
                Some(AdaptiveSage {
                    initial_free: net.gpu.available_bytes(),
                    base: net.plan,
                    mixed: Plan {
                        dit_blocks: Some(depth),
                        ..PrecisionPolicy {
                            attention: Attention::Sage,
                            ..policy
                        }
                        .resolve(net.plan.caps, false)?
                    },
                    prepared: None,
                })
            }
        } else {
            None
        };
        let sage = if net.plan.sage {
            ensure!(
                memory == Memory::High,
                "SageAttention requires high memory mode"
            );
            ensure!(
                (if net.plan.quantized {
                    net.dit.convrot256_dit()
                } else {
                    net.dit.dense_bf16_dit_blocks().is_some()
                }) && net.dit.bf16_bytes("x_embedder.proj.1.weight")?.is_some()
                    && net.decoder().bf16_bytes("conv2.weight")?.is_some(),
                "expected complete dense BF16 (sage) or 40 ConvRot256 blocks (sage-int8) and a BF16 VAE"
            );
            ensure!(
                !net.te().is_quantized() && !net.decoder().is_quantized(),
                "SageAttention does not support quantized components"
            );
            if let Some(key) = net.dit.names().find(|s| unsupported_sage_bias(s)) {
                anyhow::bail!("SageAttention does not implement DiT bias {key}");
            }
            Some(net.gpu.sage_pipeline(&net.dit, net.decoder())?)
        } else {
            None
        };
        Ok(Self {
            adaptive,
            sage,
            net,
            tokenizers: Tokenizers::new()?,
            memory,
            vulkan_image: Default::default(),
            conditions: Vec::new(),
            condition_cache_hits: 0,
        })
    }
    /// Resolve the actual per-request plan before benchmarking or logging.
    /// Generation also does this automatically, including after adapter changes.
    /// Matching standalone prompt and latent operations reuse this selection.
    /// Call again for a new request, even if dimensions and prompts are unchanged.
    pub fn prepare_precision(&mut self, req: &Request) -> Result<Plan> {
        self.vulkan_image = Default::default();
        let large_device = self.net.gpu.take_vulkan_large_epilogues().is_some();
        if let Some(choice) = &self.adaptive {
            let reason = if self.net.needs_adapter_fallback() {
                Some("Sage requires offline merged dense DiT projection LoRA")
            } else if let Some(reason) =
                choice.geometry(req.width, req.height, !self.net.deferred.is_empty())
            {
                Some(reason)
            } else if (req.width, req.height) != (512, 512)
                && (req.sampler, req.scheduler) != (Sampler::Dpm2m, Scheduler::Normal)
            {
                Some("large Auto Sage requires DPM++ 2M Normal")
            } else if req.cfg == 1. {
                Some("Sage requires two CFG branches")
            } else if req.sampler == Sampler::DpmSde {
                Some("Sage DPM SDE is not validated")
            } else if !self.short_condition(&req.prompt)? || !self.short_condition(&req.negative)? {
                Some("Sage requires at most 512 T5 tokens per branch")
            } else {
                None
            };
            self.select_sage(reason);
            if let Some(choice) = &mut self.adaptive {
                choice.prepared = Some(PreparedRequest::new(req));
            }
        }
        self.bind_sage_size(req.width, req.height)?;
        self.vulkan_image
            .prepare(self.net.plan, req.width, req.height, large_device);
        Ok(self.net.plan)
    }
    fn bind_sage_size(&mut self, width: usize, height: usize) -> Result<()> {
        if self.sage.is_some() {
            ensure!(
                !self.net.plan.quantized || [width, height] == [512, 512],
                "sage-int8 requires 512x512"
            );
            ensure!(
                anima_tensor::supported_sage_size(width, height),
                "unsupported Sage image size {width}x{height}"
            );
            self.net.plan.sage_resolution = Some([width, height]);
        }
        Ok(())
    }
    /// Detach standalone operations from the last prepared or generated request.
    /// Use this for unrelated inputs with identical prompts or dimensions.
    /// The last resolved plan remains visible until the next operation.
    pub fn clear_prepared_precision(&mut self) {
        self.vulkan_image = Default::default();
        if let Some(choice) = &mut self.adaptive {
            choice.prepared = None;
        }
    }
    fn standalone(&mut self, input: ComponentInput<'_>) -> bool {
        self.adaptive
            .as_mut()
            .is_some_and(|choice| !choice.reuse(input))
            && !self.net.needs_adapter_fallback()
    }
    fn short_condition(&self, prompt: &str) -> Result<bool> {
        if let Some((_, cond)) = self.conditions.iter().find(|(p, _)| p == prompt) {
            return Ok(cond.rows == 512);
        }
        Ok(self.tokenizers.encode(prompt)?.t5.len() <= 512)
    }
    fn select_sage(&mut self, reason: Option<&'static str>) {
        let Some(choice) = &self.adaptive else { return };
        if reason.is_none() == self.sage.is_some() {
            self.net.plan.auto_fallback = reason;
            return;
        }
        // Source BF16 widening and FP16-mediated text projection use different
        // weight representations. Invalidate both caches on either transition.
        self.conditions.clear();
        self.net.clear_cache();
        if let Some(reason) = reason {
            self.sage = None;
            self.net.plan = choice.base;
            self.net.plan.auto_fallback = Some(reason);
        } else {
            match self
                .net
                .gpu
                .sage_pipeline(&self.net.dit, self.net.decoder())
            {
                Ok(mut pipeline) => {
                    pipeline.replace_merged(self.net.deferred.clone());
                    self.sage = Some(pipeline);
                    self.net.plan = choice.mixed;
                }
                Err(error) => {
                    // Only initialization can fall back. Never retry a failed
                    // forward pass at another precision or mix its outputs.
                    eprintln!("CUDA Sage initialization failed, retaining FP16 Auto: {error:#}");
                    self.net.plan = choice.base;
                    self.net.plan.auto_fallback = Some("Sage initialization failed");
                    self.adaptive = None;
                }
            }
        }
    }
    /// Returns the last resolved plan. Call prepare_precision before the first
    /// request to inspect automatic selection without running inference.
    pub fn precision(&self) -> Plan {
        self.net.plan
    }
    /// The prepared plan and any dispatches from its last successful image.
    /// A new request replaces the previous counts, even on cancellation.
    pub fn precision_report(&self) -> serde_json::Value {
        self.vulkan_image.report(self.net.plan)
    }
    pub fn memory_mode(&self) -> Memory {
        self.memory
    }
    /// Tracked live and high-water bytes plus current Sage residency, including
    /// one shared Lt workspace. Temporary Sage activations are not counted.
    pub fn memory(&self) -> (u64, u64) {
        let (live, peak) = self.net.gpu.memory();
        let resident = self.sage.as_deref().map_or(0, SagePipeline::resident_bytes);
        (live.saturating_add(resident), peak.saturating_add(resident))
    }
    pub fn trim(&self) -> Result<()> {
        self.net.gpu.trim()
    }
    /// Unique matrices with an active, nonzero offline merge.
    pub fn merged_matrices(&self) -> usize {
        self.net.merged_matrices()
    }
    /// Replaces all active adapters atomically. Empty input unloads them.
    pub fn set_loras(&mut self, adapters: &[(PathBuf, f32)]) -> Result<Vec<AdapterReport>> {
        self.configure_loras(adapters, false)
    }
    /// Build derived weights out of place. Quantized matrices use set_loras instead.
    pub fn merge_loras(&mut self, adapters: &[(PathBuf, f32)]) -> Result<Vec<AdapterReport>> {
        self.configure_loras(adapters, true)
    }
    fn configure_loras(
        &mut self,
        adapters: &[(PathBuf, f32)],
        merge: bool,
    ) -> Result<Vec<AdapterReport>> {
        ensure!(
            self.sage.is_none() || self.adaptive.is_some() || adapters.is_empty() || merge,
            "SageAttention does not support online LoRA"
        );
        let mut reports = vec![];
        let mut loaded = vec![];
        for (path, strength) in adapters {
            let load = if merge && (self.net.plan.mixed_dit || self.net.plan.float_text) {
                anima_loader::load_lora_for_merge
            } else {
                load_lora
            };
            let mut l = load(path, &self.net.dit, Some(self.net.te()), *strength)?;
            ensure!(
                l.errors.is_empty() && !l.layers.is_empty(),
                "{}: {} matched, {} unmatched, {} errors. First error: {:?}",
                path.display(),
                l.layers.len(),
                l.unmatched.len(),
                l.errors.len(),
                l.errors.first()
            );
            reports.push(AdapterReport {
                path: path.clone(),
                matched: l.layers.len(),
                unmatched: std::mem::take(&mut l.unmatched),
                errors: l.errors.clone(),
            });
            loaded.push(l);
        }
        let share_dit = merge
            && (self.sage.is_some() || self.adaptive.is_some())
            && reports.iter().all(|r| r.unmatched.is_empty())
            && loaded
                .iter()
                .flat_map(|l| &l.layers)
                .all(|l| sage_lora_target(&l.name));
        ensure!(
            self.sage.is_none()
                || self.adaptive.is_some()
                || adapters.is_empty()
                || (share_dit && !self.net.plan.quantized),
            "SageAttention LoRA requires fully matched dense DiT projections"
        );
        // A failed switch leaves the old adapters and precision untouched.
        // Build the proposed deltas under the fallback weight policy.
        let previous = self.net.plan;
        if let Some(choice) = &self.adaptive {
            self.net.plan = choice.base;
        }
        let mode = if !merge {
            LoraMode::Online
        } else if self.adaptive.is_some() || share_dit {
            LoraMode::Deferred { sage: share_dit }
        } else {
            LoraMode::Device
        };
        let result = self.net.set_loras(loaded, mode);
        self.net.plan = previous;
        result?;
        self.clear_prepared_precision();
        if self.net.needs_adapter_fallback() {
            self.select_sage(Some(
                "Sage requires offline merged dense DiT projection LoRA",
            ));
        } else if let Some(sage) = self.sage.as_mut() {
            sage.replace_merged(self.net.deferred.clone());
        }
        self.conditions.clear();
        Ok(reports)
    }
    /// Actual positive and negative condition lookups served from cache by
    /// the most recent successful generation. Standalone encoding is excluded.
    pub fn condition_cache_hits(&self) -> usize {
        self.condition_cache_hits
    }
    fn condition(&mut self, text: &str, prefix: &str) -> Result<(Mat<B>, bool)> {
        if self.net.trace.0.is_none()
            && let Some((_, v)) = self.conditions.iter().find(|(s, _)| s == text)
        {
            return Ok((v.clone(), true));
        }
        let tokens = self.tokenizers.encode(text)?;
        ensure!(
            tokens.qwen.len() <= 32768 && tokens.t5.len() <= 32768,
            "prompt exceeds 32768 tokens"
        );
        ensure!(
            self.sage.is_none() || tokens.t5.len() <= 512,
            "SageAttention supports at most 512 T5 tokens per prompt"
        );
        let cond = self.net.encode(tokens, prefix)?;
        ensure!(
            self.sage.is_none() || (cond.rows, cond.cols) == (512, 1024),
            "SageAttention requires 512 conditioning rows with 1024 channels per prompt"
        );
        if self.conditions.len() >= 2 {
            self.conditions.remove(0);
        }
        self.conditions.push((text.to_owned(), cond.clone()));
        Ok((cond, false))
    }
    /// Encode positive and negative prompts into separate row-major FP32
    /// conditioning tensors with 1024 channels and at least 512 rows. The
    /// optional trace uses the same token and layer names as generation.
    /// Auto reuses a prepared plan for an exact prompt pair. A different pair
    /// starts a standalone operation and clears the previous request.
    pub fn encode_prompts(
        &mut self,
        prompt: &str,
        negative: &str,
        trace: Option<&Path>,
    ) -> Result<[Vec<f32>; 2]> {
        if self.standalone(ComponentInput::Prompts(prompt, negative)) {
            let short = self.short_condition(prompt)? && self.short_condition(negative)?;
            self.select_sage((!short).then_some("Sage requires at most 512 T5 tokens per branch"));
        }
        if self.sage.is_some() {
            check_sage_trace(trace)?;
        }
        let previous = std::mem::replace(&mut self.net.trace.0, trace.map(Path::to_owned));
        let batch = std::mem::replace(&mut self.net.cfg_batch, 1);
        let result = (|| {
            let (p, _) = self.condition(prompt, "")?;
            let (n, _) = self.condition(negative, "neg_")?;
            Ok([self.net.read(&p)?, self.net.read(&n)?])
        })();
        self.net.trace.0 = previous;
        self.net.cfg_batch = batch;
        if self.memory == Memory::Normal {
            self.net.clear_cache();
        }
        result
    }
    /// Apply the pixel convention of the selected VAE profile.
    pub fn quantize_rgb(&self, y: &[f32]) -> Vec<u8> {
        y.iter()
            .map(|v| {
                let value = (v.clamp(-1., 1.) + 1.) * 127.5;
                if self.net.plan.mixed_vae {
                    value as u8
                } else {
                    value.round_ties_even() as u8
                }
            })
            .collect()
    }
    fn decode_image(&mut self, z: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        if let Some(sage) = &mut self.sage {
            let y = sage.decode_image(z, width, height)?;
            ensure!(
                y.len() == width * height * 3,
                "invalid Sage VAE output shape"
            );
            Ok(y)
        } else {
            self.net.decode(z, height / 8, width / 8)
        }
    }
    /// Decode a single NCHW flow latent into the unclamped HWC RGB tensor.
    /// Dimensions refer to output pixels. This uses the same decoder and
    /// precision policy as generation, without running the denoiser.
    /// Auto reuses a prepared plan for matching dimensions. For an unrelated
    /// latent of the same size call clear_prepared_precision first.
    pub fn decode_latent(&mut self, z: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        ensure!(
            [width, height]
                .iter()
                .all(|n| (16..=4096).contains(n) && n.is_multiple_of(16))
                && z.len() == width * height / 4
                && z.iter().all(|v| v.is_finite()),
            "invalid VAE input"
        );
        if self.standalone(ComponentInput::Latent(width, height))
            && let Some(choice) = &self.adaptive
        {
            self.select_sage(choice.geometry(width, height, !self.net.deferred.is_empty()));
        }
        self.bind_sage_size(width, height)?;
        self.net.gpu.profile_label("image.begin");
        let result = self.decode_image(z, width, height);
        self.net.gpu.profile_label("image.end");
        if self.memory == Memory::Normal {
            self.net.clear_cache();
        }
        let rgb = result?;
        ensure!(
            rgb.iter().all(|v| v.is_finite()),
            "non-finite decoder output"
        );
        Ok(rgb)
    }

    /// Callback receives (completed steps, total). Return false to cancel.
    pub fn generate(
        &mut self,
        req: &Request,
        progress: impl FnMut(usize, usize) -> bool,
    ) -> Result<Image> {
        let result = self.generate_image(req, progress);
        if result.is_err()
            && let Some(sage) = &mut self.sage
        {
            sage.finish_denoise();
        }
        // Close the hint on every Result path. Counts from a partial image
        // (including a failed final trace write) never enter the report.
        self.vulkan_image
            .finish(result.is_ok(), self.net.gpu.take_vulkan_large_epilogues());
        result
    }

    fn generate_image(
        &mut self,
        req: &Request,
        mut progress: impl FnMut(usize, usize) -> bool,
    ) -> Result<Image> {
        let (w, h) = (req.width, req.height);
        ensure!(
            w.is_multiple_of(16)
                && h.is_multiple_of(16)
                && (16..=4096).contains(&w)
                && (16..=4096).contains(&h),
            "image dimensions must be multiples of 16 in 16..4096"
        );
        ensure!(
            (1..=10000).contains(&req.steps)
                && req.cfg.is_finite()
                && req.shift.is_finite()
                && req.shift > 0.,
            "invalid steps, CFG or shift"
        );
        self.prepare_precision(req)?;
        if self.sage.is_some() {
            check_sage_trace(req.trace.as_deref())?;
            ensure!(
                req.cfg != 1.,
                "SageAttention requires two CFG branches (CFG != 1)"
            );
        }
        ensure!(progress(0, req.steps), "cancelled");
        self.net.gpu.profile_label("image.begin");
        self.net.trace.0 = req.trace.clone();
        self.net.cfg_batch = 1;
        let start = Instant::now();
        let (positive, positive_hit) = self.condition(&req.prompt, "")?;
        let mut hits = usize::from(positive_hit);
        let negative = if req.cfg != 1. || self.net.trace.0.is_some() {
            let (negative, negative_hit) = self.condition(&req.negative, "neg_")?;
            hits += usize::from(negative_hit);
            Some(negative)
        } else {
            None
        };
        if let Some(sage) = &mut self.sage {
            let n = negative
                .as_ref()
                .context("missing Sage negative condition")?;
            ensure!(
                (positive.rows, positive.cols, n.rows, n.cols) == (512, 1024, 512, 1024),
                "expected padded Sage conditioning"
            );
            if !sage.prepare_device(&positive.data, &n.data, w, h)? {
                sage.prepare_image(&self.net.read(&positive)?, &self.net.read(n)?, w, h)?;
            }
            self.net.cfg_batch = 2;
        }
        self.net.gpu.sync()?;
        let text = start.elapsed();
        if self.memory == Memory::Normal {
            self.net.clear_cache();
        }
        // Batch only complete, equally padded context rows. Never append more
        // zero keys to make two different lengths fit one attention dispatch.
        let pair = if let Some(n) = &negative
            && self.sage.is_none()
            && self.net.plan.allow_cfg_batch
            && self.memory == Memory::High
            && h * w <= 1024 * 1024
            && n.rows == positive.rows
            && n.cols == positive.cols
            && n.rows <= 1024
        {
            self.net.cfg_batch = 2;
            Some(network::Matrix {
                data: self
                    .net
                    .gpu
                    .concat(&[(&positive.data, positive.len()), (&n.data, n.len())])?,
                rows: 2 * positive.rows,
                cols: positive.cols,
            })
        } else {
            None
        };
        let net = &self.net;
        if self.vulkan_image.enabled() {
            net.gpu.begin_mixed_dit(w, h, net.cfg_batch);
        }
        net.gpu.profile_label("sampler");
        let len = h * w / 4;
        let mut cpu = CpuRng::new(req.seed);
        let mut nv = NvRng::new(req.seed);
        let mut rng = |n| {
            if req.nv_rng {
                nv.sample(n)
            } else {
                cpu.sample(n)
            }
        };
        let x = req.noise.clone().unwrap_or_else(|| rng(len));
        ensure!(
            x.len() == len && x.iter().all(|v| v.is_finite()),
            "initial noise must have {len} finite f32 values"
        );
        net.trace.save("noise", &x)?;
        let start = Instant::now();
        let mut first = true;
        // Keys and values are constant across all evaluations of the same
        // conditioning. Never share them between CFG branches or requests.
        let mut standard = if self.sage.is_none() {
            let branches = std::iter::once(pair.as_ref().unwrap_or(&positive))
                .chain(negative.as_ref().filter(|_| pair.is_none()))
                .map(|context| dit::Branch::<B> {
                    context,
                    kv: (self.memory == Memory::High && context.rows <= 1024 * net.cfg_batch)
                        .then(network::Kv::<B>::new),
                })
                .collect::<Vec<_>>();
            let phases = dit::spatial_phases(h / 16, w / 16).repeat(net.cfg_batch);
            let rope = network::Matrix {
                data: net.gpu.spatial_angles(&phases)?,
                rows: phases.len() / 64,
                cols: 128,
            };
            Some((branches, rope))
        } else {
            None
        };
        let clean = net.plan.mixed_dit;
        let x = anima_sampler::sample_predictions(
            req.sampler,
            req.scheduler,
            req.steps,
            req.shift,
            x,
            &mut rng,
            &mut |_, x, t| {
                let (p, n) = if let Some(sage) = &mut self.sage {
                    let [p, n] = sage.predict(x, t, net.trace.0.as_deref())?;
                    ensure!(
                        p.len() == len && n.len() == len,
                        "invalid Sage prediction shape"
                    );
                    (p, Some(n))
                } else {
                    let (branches, rope) = standard.as_mut().context("missing DiT inputs")?;
                    let mut estimates = net
                        .predict(x, t, branches, (h / 16, w / 16), rope, first)?
                        .into_iter();
                    (
                        estimates.next().context("missing positive prediction")?,
                        estimates.next(),
                    )
                };
                let Some(n) = n else {
                    net.gpu.profile_label("sampler");
                    first = false;
                    return Ok(if clean {
                        p.into_iter().zip(x).map(|(p, &x)| x - t * p).collect()
                    } else {
                        p
                    });
                };
                if first {
                    net.trace.save("pred", &p)?;
                    net.trace.save("neg_pred", &n)?;
                    first = false;
                }
                net.gpu.profile_label("cfg");
                let blended = p
                    .into_iter()
                    .zip(n)
                    .zip(x)
                    .map(|((p, n), &x)| {
                        let (p, n) = if clean {
                            (x - t * p, x - t * n)
                        } else {
                            (p, n)
                        };
                        n + req.cfg * (p - n)
                    })
                    .collect();
                net.gpu.profile_label("sampler");
                Ok(blended)
            },
            &mut |step, x| {
                ensure!(
                    x.iter().all(|v| v.is_finite()),
                    "non-finite latent at step {step}"
                );
                net.trace.save(&format!("step{step}"), x)?;
                ensure!(progress(step, req.steps), "cancelled");
                Ok(())
            },
            |grid| net.gpu.dpm_coefficients(grid),
            clean,
        )?;
        drop(standard);
        let denoise_peak = self
            .sage
            .as_deref_mut()
            .and_then(SagePipeline::finish_denoise)
            .map_or(0, |prior| net.gpu.memory().1.saturating_add(prior));
        let denoise = start.elapsed();
        if self.memory == Memory::Normal {
            net.clear_cache();
        }
        let start = Instant::now();
        let y = self.decode_image(&x, w, h).context("decoding image")?;
        let net = &self.net;
        ensure!(y.iter().all(|v| v.is_finite()), "non-finite decoder output");
        net.trace.save("vae", &y)?;
        let rgb = self.quantize_rgb(&y);
        if net.trace.0.is_some() {
            net.trace
                .save("rgb", &rgb.iter().map(|&v| v as f32).collect::<Vec<_>>())?;
        }
        let decode = start.elapsed();
        if self.memory == Memory::Normal {
            net.clear_cache();
        }
        let (live, peak) = self.memory();
        net.gpu.profile_label("image.end");
        self.condition_cache_hits = hits;
        Ok(Image {
            rgb,
            width: w,
            height: h,
            stats: Stats {
                cfg_batch: net.cfg_batch,
                text,
                denoise,
                decode,
                live,
                peak: peak.max(denoise_peak),
            },
        })
    }
}

fn unsupported_sage_bias(key: &str) -> bool {
    key.ends_with(".bias")
        && [
            "blocks.",
            "x_embedder.",
            "t_embedder.",
            "t_embedding_norm.",
            "final_layer.",
        ]
        .iter()
        .any(|prefix| key.starts_with(prefix))
}

// The shared text path writes before the native DiT checks create_new.
// Reject old results up front so they cannot become a mixture of two runs.
fn check_sage_trace(trace: Option<&Path>) -> Result<()> {
    if let Some(dir) = trace {
        std::fs::create_dir_all(dir)?;
        ensure!(
            std::fs::read_dir(dir)?.next().transpose()?.is_none(),
            "Sage trace requires an empty directory: {}",
            dir.display()
        );
    }
    Ok(())
}
#[cfg(test)]
mod sage_trace_tests {
    use super::*;
    #[test]
    fn standalone_inputs_match_only_the_prepared_pair_or_geometry() {
        use ComponentInput::{Latent, Prompts};
        let req = Request {
            prompt: "forest".into(),
            negative: "blurry".into(),
            height: 384,
            ..Default::default()
        };
        let prepared = PreparedRequest::new(&req);
        assert!(prepared.matches(Prompts("forest", "blurry")));
        assert!(!prepared.matches(Prompts("blurry", "forest")));
        assert!(!prepared.matches(Prompts("forest", "")));
        assert!(!prepared.matches(Prompts("lake", "blurry")));
        assert!(prepared.matches(Latent(512, 384)));
        assert!(!prepared.matches(Latent(384, 512)));
        assert!(!prepared.matches(Latent(512, 512)));
    }

    #[test]
    fn unrelated_component_drops_the_whole_prepared_request() -> Result<()> {
        use ComponentInput::{Latent, Prompts};
        let policy = PrecisionPolicy::default();
        let caps = anima_tensor::Capabilities {
            native_bf16: true,
            ..Default::default()
        };
        let req = Request::default();
        let mut choice = AdaptiveSage {
            initial_free: None,
            base: policy.resolve(caps, false)?,
            mixed: PrecisionPolicy {
                attention: Attention::Sage,
                ..policy
            }
            .resolve(caps, false)?,
            prepared: None,
        };
        assert_eq!(choice.geometry(512, 512, true), None);
        choice.mixed.dit_blocks = Some(28);
        for (w, h) in [(768, 768), (1024, 1024), (832, 1216), (1216, 832)] {
            choice.initial_free = None;
            assert!(choice.geometry(w, h, false).is_some());
            choice.initial_free = Some((12 << 30) - 1);
            assert!(choice.geometry(w, h, false).is_some());
            choice.initial_free = Some(12 << 30);
            assert_eq!(choice.geometry(w, h, false), None);
            assert!(choice.geometry(w, h, true).is_some());
            choice.mixed.dit_blocks = Some(40);
            assert!(choice.geometry(w, h, false).is_some());
            choice.mixed.dit_blocks = Some(28);
        }
        assert!(choice.geometry(1664, 608, false).is_some());
        assert!(!choice.reuse(Latent(512, 512)));
        for input in [Latent(512, 384), Prompts("", "other")] {
            choice.prepared = Some(PreparedRequest::new(&req));
            assert!(choice.reuse(Prompts("", "")));
            assert!(choice.reuse(Latent(512, 512)));
            assert!(!choice.reuse(input));
            assert!(!choice.reuse(Prompts("", "")));
            assert!(!choice.reuse(Latent(512, 512)));
        }
        Ok(())
    }

    #[test]
    fn reject_populated_sage_trace_before_text_writes() -> Result<()> {
        let folder = std::env::temp_dir().join(format!(
            "anima-sage-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&folder)?;
        check_sage_trace(Some(&folder))?;
        let old = folder.join("text.bin");
        std::fs::write(&old, b"original")?;
        assert!(check_sage_trace(Some(&folder)).is_err());
        assert_eq!(std::fs::read(&old)?, b"original");
        std::fs::remove_file(old)?;
        std::fs::remove_dir(folder)?;
        Ok(())
    }
}
