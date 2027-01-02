//! Immutable per-engine plan. A change of plan always creates a fresh
//! weight, condition and KV cache and cannot affect another engine.
use anima_tensor::{Capabilities, VulkanLargeEpilogues};
use anyhow::{Result, ensure};
use std::str::FromStr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    #[default]
    Auto,
    Precise,
    Fast,
}
impl FromStr for Precision {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "precise" => Ok(Self::Precise),
            "fast" => Ok(Self::Fast),
            _ => Err("expected auto, precise or fast".into()),
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Attention {
    #[default]
    Auto,
    Fp16,
    Reference,
    /// Require the SM89 BF16 pipeline even when Auto would otherwise fall back.
    Sage,
    /// Experimental 40-block ConvRot256 projections with SM89 Sage attention.
    SageInt8,
}
impl FromStr for Attention {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "fp16" => Ok(Self::Fp16),
            "reference" => Ok(Self::Reference),
            "sage" => Ok(Self::Sage),
            "sage-int8" => Ok(Self::SageInt8),
            _ => Err("expected auto, fp16, reference, sage or sage-int8".into()),
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct PrecisionPolicy {
    pub mode: Precision,
    pub dit: Option<Precision>,
    pub text: Option<Precision>,
    /// Expand dense Qwen and adapter weights directly to FP32, preserving
    /// original BF16 bits as in the unforced Forge profile.
    pub source_text_weights: bool,
    pub vae: Option<Precision>,
    pub attention: Attention,
    pub serial_cfg: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub mode: Precision,
    pub mixed_dit: bool,
    pub mixed_vae: bool,
    pub float_text: bool,
    pub source_text_weights: bool,
    pub half_attention: bool,
    pub sage: bool,
    /// Width and height of the prepared Sage request, in output pixels.
    pub sage_resolution: Option<[usize; 2]>,
    /// Populated after inspecting the model, independent of the file name.
    pub dit_blocks: Option<usize>,
    /// Automatic selection is resolved against the model and the request.
    pub auto_fallback: Option<&'static str>,
    pub allow_cfg_batch: bool,
    pub packed: bool,
    pub quantized: bool,
    pub caps: Capabilities,
}

impl PrecisionPolicy {
    pub fn resolve(self, caps: Capabilities, quantized: bool) -> Result<Plan> {
        let dit = self.dit.unwrap_or(self.mode);
        let text = self.text.unwrap_or(self.mode);
        let vae = self.vae.unwrap_or(self.mode);
        let sage = matches!(self.attention, Attention::Sage | Attention::SageInt8);
        if sage {
            ensure!(
                [self.mode, dit, text, vae]
                    .iter()
                    .all(|p| *p == Precision::Auto),
                "SageAttention requires Auto precision for the engine and all components"
            );
            ensure!(
                caps.native_bf16,
                "SageAttention requires the CUDA SM89 BF16 pipeline"
            );
            ensure!(
                quantized == (self.attention == Attention::SageInt8),
                "sage requires dense weights and sage-int8 requires ConvRot256"
            );
            ensure!(!self.serial_cfg, "SageAttention requires batched CFG");
        }
        ensure!(
            !self.source_text_weights || text == Precision::Auto,
            "source text weights require the Auto FP32 text path"
        );
        let mixed_dit = dit != Precision::Precise;
        let mixed_vae = vae != Precision::Precise;
        ensure!(
            self.mode != Precision::Precise
                || (!mixed_dit && !mixed_vae && text == Precision::Precise),
            "precise mode cannot be combined with mixed components"
        );
        let half_attention = match self.attention {
            Attention::Auto => mixed_dit && caps.half_attention,
            Attention::Fp16 => {
                ensure!(
                    mixed_dit && caps.half_attention,
                    "FP16 attention requires mixed DiT and a supported device"
                );
                true
            }
            Attention::Reference | Attention::Sage | Attention::SageInt8 => false,
        };
        Ok(Plan {
            dit_blocks: None,
            mode: self.mode,
            mixed_dit,
            mixed_vae,
            half_attention,
            sage,
            sage_resolution: None,
            auto_fallback: None,
            allow_cfg_batch: sage || (half_attention && !self.serial_cfg),
            float_text: text == Precision::Auto,
            source_text_weights: self.source_text_weights || sage,
            packed: caps.packed_gemm && !sage,
            quantized,
            caps,
        })
    }
}

impl Plan {
    pub fn report(&self) -> serde_json::Value {
        let c = self.caps;
        if self.sage {
            let mut report = serde_json::json!({
                "mode": "auto", "sage": true, "experimental": true,
                "dit": "bf16", "dit_blocks": self.dit_blocks, "accelerated_bf16": true,
                "text": "fp32-dense", "source_text_weights": true,
                "dense_text_weights": "source to FP32", "dense_text_kernel": c.dense_text,
                "text_projection": "fp32 dense",
                "gemm": "cuBLASLt BF16 x BF16 -> BF16, FP32 accumulation",
                "cross_kv": "per-request INT8 K, FP8 V and FP32 scales, invalidated before each conditioning upload",
                "gemm_plan": "TN, first heuristic, 32 MiB shared on the same stream, beta=0 full overwrite",
                "attention": "SageAttention 2 SM89, per-thread INT8 QK, E4M3FN PV with FP16 tile and FP32 accumulation",
                "vae": "BF16 implicit MMA stem, tiled im2col and cuBLASLt (no split-K), FP32 accumulation and RGB FMA, BF16 bias and residual",
                "vae_attention": "BF16 Tensor Core SDPA, FP32 online softmax and accumulation",
                "residual": "bf16", "normalization": "fp32 reduction, bf16 output",
                "sampler": "fp32", "cfg": "two batched branches", "resolution": self.sage_resolution,
                "condition_rows": 512, "quantized": false, "quantization": null,
                "fallback": null, "packed_mlp_kernel": null, "packed_gelu_col": false,
                "memory_accounting": "Backend tracked live and peak plus current Sage resident bytes. Includes one 32 MiB Lt workspace shared by DiT and VAE. Excludes transient Sage activations and kernel allocation peaks.",
                "differences": "SM89 BF16. Convolution and SDPA equivalence verified only for the tested driver, weights, shapes and requests."
            });
            if c.compact_text_bf16 {
                report["text_weight_cache"] =
                    "retain aligned BF16 source matrices, widen on GPU before FP32 text GEMM"
                        .into();
            }
            if self.quantized {
                report["quantized"] = true.into();
                report["quantization"] =
                    "ConvRot256 W8A8, rowwise INT8 activations and channelwise INT8 weights".into();
                report["gemm"] = "40 blocks with INT32 accumulation and BF16 outputs, BF16 for embedding and final projections".into();
                report["gemm_plan"] = "dp4a for two rows, cuBLASLt INT8 TN zero workspace for larger matrices, FP32 row then column scaling".into();
            }
            return report;
        }
        serde_json::json!({
            "mode":format!("{:?}",self.mode).to_ascii_lowercase(),
            "dit_blocks": self.dit_blocks,
            "dit":if self.mixed_dit {"fp16"} else {"fp16-products-fp32-activations"},
            "text":if self.float_text {"fp32-dense"} else {"fp16-products-fp32-activations"},
            "source_text_weights":self.source_text_weights,
            "dense_text_weights":if self.source_text_weights {"source to FP32"} else if self.float_text {"FP16 to FP32"} else {"reference"},
            "vae":if self.mixed_vae {"fp16-conv-fp32-acc"} else {"fp16-products-fp32-activations"},
            "attention":if self.half_attention {c.mixed_attention} else {c.attention},
            "dense_text_kernel":self.float_text.then_some(c.dense_text),
            "packed_mlp_kernel":(self.packed && self.mixed_dit && !self.quantized).then_some(c.packed_mlp),
            "gemm":c.gemm, "packed_gelu_col":self.packed && (self.mixed_dit||self.mixed_vae),
            "residual":"fp32","normalization":"fp32 reduction","sampler":"fp32",
            "cfg":if self.allow_cfg_batch {"adaptive, see cfg_batch"} else {"serial, shared modulation and first self-attention"},
            "quantized":self.quantized,
            "sage":false, "accelerated_bf16":false, "native_bf16_available":c.native_bf16,
            "vae_attention":"fp32",
            "text_projection":if self.float_text {"fp32 dense; quantized matrices and online adapter deltas use FP16 products"} else {"fp16 products"},
            "fallback":self.auto_fallback.or_else(|| (self.mixed_dit && !self.half_attention).then_some(if c.half_attention {"requested reference attention"} else {"device lacks enabled FP16 SDPA"})),
            "quantization":self.quantized.then_some("packed storage, FP16 products, FP32 accumulation"),
            "differences":if self.mixed_dit {
                "Forge FP16 / PyTorch comparison profile. No SageAttention INT8/FP8. FP32 VAE attention and inter-op storage. Numerical differences possible."
            } else {"reference arithmetic; exactness depends on hardware and inputs"}
        })
    }
}

/// Per-engine image accounting stays out of the public immutable Plan.
/// A prepared request carries zero counts. A failed image publishes none.
#[derive(Default)]
pub(super) struct VulkanImage {
    counters: Option<VulkanLargeEpilogues>,
}

impl VulkanImage {
    pub fn prepare(&mut self, plan: Plan, width: usize, height: usize, device_enabled: bool) {
        self.counters = (device_enabled
            && plan.mixed_dit
            && plan.half_attention
            && plan.packed
            && !plan.sage
            && !plan.quantized
            && VulkanLargeEpilogues::request_rows(width, height, 1).is_some())
        .then(VulkanLargeEpilogues::default);
    }

    pub fn enabled(&self) -> bool {
        self.counters.is_some()
    }

    pub fn finish(&mut self, success: bool, counts: Option<VulkanLargeEpilogues>) {
        self.counters = if success && self.enabled() {
            counts
        } else {
            None
        };
    }

    pub fn report(&self, plan: Plan) -> serde_json::Value {
        let mut result = plan.report();
        let mut dispatches = Vec::new();
        if let Some(stats) = self.counters {
            for (kernel, n, counts) in [
                ("round128", 2048, stats.round128),
                ("gelu128", 8192, stats.gelu128),
            ] {
                for (m, count) in VulkanLargeEpilogues::ROWS.into_iter().zip(counts) {
                    if count != 0 {
                        dispatches.push(
                            serde_json::json!({"kernel":kernel,"mnk":[m,n,2048],"count":count}),
                        );
                    }
                }
            }
        }
        result["vulkan_large_epilogues_enabled"] = self.enabled().into();
        result["vulkan_large_epilogues"] = (!dispatches.is_empty()).into();
        result["vulkan_large_epilogue_dispatches"] = dispatches.into();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vulkan_large_epilogues_only_publish_complete_eligible_images() {
        let caps = Capabilities {
            packed_gemm: true,
            half_attention: true,
            ..Default::default()
        };
        let plan = PrecisionPolicy::default().resolve(caps, false).unwrap();
        let mut image = VulkanImage::default();
        let counts = Some(VulkanLargeEpilogues {
            round128: [0, 0, 2016, 0],
            gelu128: [0, 0, 336, 0],
        });
        let inactive = |image: &VulkanImage, enabled: bool| {
            let report = image.report(plan);
            assert_eq!(report["vulkan_large_epilogues_enabled"], enabled);
            assert_eq!(report["vulkan_large_epilogues"], false);
            assert_eq!(
                report["vulkan_large_epilogue_dispatches"],
                serde_json::json!([])
            );
        };
        for (w, h, device) in [
            (512, 512, true),
            (512, 1152, true),
            (2048, 512, true),
            (1216, 832, true),
            (768, 768, false),
            (1024, 1024, false),
        ] {
            image.prepare(plan, w, h, device);
            inactive(&image, false);
            image.finish(true, counts);
            inactive(&image, false);
        }
        for excluded in [
            Plan {
                mixed_dit: false,
                ..plan
            },
            Plan {
                half_attention: false,
                ..plan
            },
            Plan {
                quantized: true,
                ..plan
            },
            Plan { sage: true, ..plan },
            Plan {
                packed: false,
                ..plan
            },
        ] {
            image.prepare(excluded, 768, 768, true);
            inactive(&image, false);
        }
        for _ in 0..2 {
            image.prepare(plan, 768, 768, true);
            inactive(&image, true);
            image.finish(true, counts);
            let report = image.report(plan);
            assert_eq!(report["vulkan_large_epilogues_enabled"], true);
            assert_eq!(report["vulkan_large_epilogues"], true);
            assert_eq!(
                report["vulkan_large_epilogue_dispatches"],
                serde_json::json!([
                    {"kernel":"round128","mnk":[4608,2048,2048],"count":2016},
                    {"kernel":"gelu128","mnk":[4608,8192,2048],"count":336}
                ])
            );
            image.prepare(plan, 1024, 1024, true);
            inactive(&image, true);
            image.finish(false, counts);
            inactive(&image, false);
        }
        assert!(plan.report().get("vulkan_large_epilogues").is_none());
    }

    #[test]
    fn requesting_sage_requires_the_complete_profile() {
        let caps = Capabilities {
            native_bf16: true,
            half_attention: true,
            packed_gemm: true,
            ..Default::default()
        };
        let auto = PrecisionPolicy::default().resolve(caps, false).unwrap();
        assert!(!auto.sage && auto.half_attention && !auto.source_text_weights);
        let p = PrecisionPolicy {
            attention: "sage".parse().unwrap(),
            ..Default::default()
        };
        let plan = p.resolve(caps, false).unwrap();
        assert!(plan.sage && plan.allow_cfg_batch && !plan.half_attention && !plan.packed);
        assert!(plan.float_text && plan.source_text_weights && plan.mixed_dit && plan.mixed_vae);
        let report = plan.report();
        assert!(report["resolution"].is_null());
        for size in [
            [512, 512],
            [768, 768],
            [1024, 1024],
            [832, 1216],
            [1216, 832],
        ] {
            let prepared = Plan {
                sage_resolution: Some(size),
                ..plan
            };
            assert_eq!(prepared.report()["resolution"], serde_json::json!(size));
        }
        assert_eq!(report["experimental"], true);
        assert_eq!(report["dit"], "bf16");
        assert!(report["fallback"].is_null());
        assert!(p.resolve(Default::default(), false).is_err());
        assert!(p.resolve(caps, true).is_err());
        let w8 = PrecisionPolicy {
            attention: "sage-int8".parse().unwrap(),
            ..p
        };
        assert!(w8.resolve(caps, false).is_err());
        assert!(w8.resolve(Default::default(), true).is_err());
        let packed = w8.resolve(caps, true).unwrap();
        assert!(packed.sage && packed.quantized && packed.source_text_weights);
        assert_eq!(packed.report()["quantized"], true);
        assert!(!PrecisionPolicy::default().resolve(caps, true).unwrap().sage);
        assert!(
            PrecisionPolicy {
                serial_cfg: true,
                ..p
            }
            .resolve(caps, false)
            .is_err()
        );
        for mode in [Precision::Fast, Precision::Precise] {
            for invalid in [
                PrecisionPolicy { mode, ..p },
                PrecisionPolicy {
                    dit: Some(mode),
                    ..p
                },
                PrecisionPolicy {
                    text: Some(mode),
                    ..p
                },
                PrecisionPolicy {
                    vae: Some(mode),
                    ..p
                },
            ] {
                assert!(invalid.resolve(caps, false).is_err());
            }
        }
    }
    #[test]
    fn source_weights_require_dense_text() {
        let mut p = PrecisionPolicy {
            source_text_weights: true,
            ..Default::default()
        };
        assert!(
            p.resolve(Default::default(), false)
                .unwrap()
                .source_text_weights
        );
        p.text = Some(Precision::Fast);
        assert!(p.resolve(Default::default(), false).is_err());
        p.text = None;
        p.mode = Precision::Precise;
        assert!(p.resolve(Default::default(), false).is_err());
    }
    #[test]
    fn resolution() {
        let c = Capabilities {
            half_attention: true,
            ..Default::default()
        };
        let mut p = PrecisionPolicy::default();
        let a = p.resolve(c, false).unwrap();
        assert!(a.allow_cfg_batch);
        assert!(
            !PrecisionPolicy {
                serial_cfg: true,
                ..p
            }
            .resolve(c, false)
            .unwrap()
            .allow_cfg_batch
        );
        assert!(a.float_text && a.mixed_dit && a.mixed_vae && a.half_attention);
        assert!(!p.resolve(Default::default(), false).unwrap().half_attention);
        p.mode = Precision::Precise;
        let a = p.resolve(c, false).unwrap();
        assert!(!a.mixed_dit && !a.mixed_vae && !a.half_attention && !a.float_text);
        p.attention = Attention::Fp16;
        assert!(p.resolve(c, false).is_err());
        p.mode = Precision::Fast;
        assert!(p.resolve(Default::default(), false).is_err());
        let a = p.resolve(c, true).unwrap();
        assert!(a.quantized && !a.float_text && a.half_attention);
    }
}
