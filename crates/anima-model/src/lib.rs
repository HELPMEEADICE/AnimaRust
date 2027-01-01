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
use anima_tensor::Backend;
use anyhow::{Context, Result, ensure};
use network::{Mat, Network};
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
pub struct Engine<B: Backend> {
    net: Network<B>,
    tokenizers: Tokenizers,
    memory: Memory,
    conditions: Vec<(String, Mat<B>)>,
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
        let memory = if memory == Memory::Auto {
            let gib = 1u64 << 30;
            let depth = net.dit.blocks("blocks.");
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
        Ok(Self {
            net,
            tokenizers: Tokenizers::new()?,
            memory,
            conditions: Vec::new(),
        })
    }
    pub fn precision(&self) -> Plan {
        self.net.plan
    }
    pub fn memory_mode(&self) -> Memory {
        self.memory
    }
    pub fn memory(&self) -> (u64, u64) {
        self.net.gpu.memory()
    }
    pub fn trim(&self) -> Result<()> {
        self.net.gpu.trim()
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
        self.net.set_loras(loaded, merge)?;
        self.conditions.clear();
        Ok(reports)
    }
    fn condition(&mut self, text: &str, prefix: &str) -> Result<Mat<B>> {
        if self.net.trace.0.is_none()
            && let Some((_, v)) = self.conditions.iter().find(|(s, _)| s == text)
        {
            return Ok(v.clone());
        }
        let tokens = self.tokenizers.encode(text)?;
        ensure!(
            tokens.qwen.len() <= 32768 && tokens.t5.len() <= 32768,
            "prompt exceeds 32768 tokens"
        );
        let cond = self.net.encode(tokens, prefix)?;
        if self.conditions.len() >= 2 {
            self.conditions.remove(0);
        }
        self.conditions.push((text.to_owned(), cond.clone()));
        Ok(cond)
    }
    /// Encode positive and negative prompts into separate row-major FP32
    /// conditioning tensors with 1024 channels and at least 512 rows. The
    /// optional trace uses the same token and layer names as generation.
    pub fn encode_prompts(
        &mut self,
        prompt: &str,
        negative: &str,
        trace: Option<&Path>,
    ) -> Result<[Vec<f32>; 2]> {
        let previous = std::mem::replace(&mut self.net.trace.0, trace.map(Path::to_owned));
        let batch = std::mem::replace(&mut self.net.cfg_batch, 1);
        let result = (|| {
            let p = self.condition(prompt, "")?;
            let n = self.condition(negative, "neg_")?;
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
    /// Decode a single NCHW flow latent into the unclamped HWC RGB tensor.
    /// Dimensions refer to output pixels. This uses the same decoder and
    /// precision policy as generation, without running the denoiser.
    pub fn decode_latent(&mut self, z: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        ensure!(
            [width, height]
                .iter()
                .all(|n| (16..=4096).contains(n) && n.is_multiple_of(16))
                && z.len() == width * height / 4
                && z.iter().all(|v| v.is_finite()),
            "invalid VAE input"
        );
        self.net.gpu.profile_label("image.begin");
        let result = self.net.decode(z, height / 8, width / 8);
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
        ensure!(progress(0, req.steps), "cancelled");
        self.net.gpu.profile_label("image.begin");
        self.net.trace.0 = req.trace.clone();
        self.net.cfg_batch = 1;
        let start = Instant::now();
        let positive = self.condition(&req.prompt, "")?;
        let negative = if req.cfg != 1. || self.net.trace.0.is_some() {
            Some(self.condition(&req.negative, "neg_")?)
        } else {
            None
        };
        self.net.gpu.sync()?;
        let text = start.elapsed();
        if self.memory == Memory::Normal {
            self.net.clear_cache();
        }
        // Batch only complete, equally padded context rows. Never append more
        // zero keys to make two different lengths fit one attention dispatch.
        let pair = if let Some(n) = &negative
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
        let mut branches = std::iter::once(pair.as_ref().unwrap_or(&positive))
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
        let clean = net.plan.mixed_dit;
        let x = anima_sampler::sample_predictions(
            req.sampler,
            req.scheduler,
            req.steps,
            req.shift,
            x,
            &mut rng,
            &mut |_, x, t| {
                let mut estimates = net
                    .predict(x, t, &mut branches, (h / 16, w / 16), &rope, first)?
                    .into_iter();
                let p = estimates.next().context("missing positive prediction")?;
                let Some(n) = estimates.next() else {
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
        drop((branches, rope));
        let denoise = start.elapsed();
        if self.memory == Memory::Normal {
            net.clear_cache();
        }
        let start = Instant::now();
        let y = net.decode(&x, h / 8, w / 8).context("decoding image")?;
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
        let (live, peak) = net.gpu.memory();
        net.gpu.profile_label("image.end");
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
                peak,
            },
        })
    }
}
