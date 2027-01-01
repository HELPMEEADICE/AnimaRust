//! Immutable per-engine plan. A change of plan always creates a fresh
//! weight, condition and KV cache and cannot affect another engine.
use anima_tensor::Capabilities;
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
}
impl FromStr for Attention {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "fp16" => Ok(Self::Fp16),
            "reference" => Ok(Self::Reference),
            _ => Err("expected auto, fp16 or reference".into()),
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
            Attention::Reference => false,
        };
        Ok(Plan {
            mode: self.mode,
            mixed_dit,
            mixed_vae,
            half_attention,
            allow_cfg_batch: half_attention && !self.serial_cfg,
            float_text: text == Precision::Auto,
            source_text_weights: self.source_text_weights,
            packed: caps.packed_gemm,
            quantized,
            caps,
        })
    }
}

impl Plan {
    pub fn report(&self) -> serde_json::Value {
        let c = self.caps;
        serde_json::json!({
            "mode":format!("{:?}",self.mode).to_ascii_lowercase(),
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
            "accelerated_bf16":c.native_bf16,
            "vae_attention":"fp32",
            "text_projection":if self.float_text {"fp32 dense; quantized matrices and online adapter deltas use FP16 products"} else {"fp16 products"},
            "fallback":(self.mixed_dit && !self.half_attention).then_some(if c.half_attention {"requested reference attention"} else {"device lacks enabled FP16 SDPA"}),
            "quantization":self.quantized.then_some("packed storage, FP16 products, FP32 accumulation"),
            "differences":if self.mixed_dit {
                "Forge FP16 / PyTorch comparison profile. No SageAttention INT8/FP8. FP32 VAE attention and inter-op storage. Numerical differences possible."
            } else {"reference arithmetic; exactness depends on hardware and inputs"}
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
