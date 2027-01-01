//! Immutable file-backed tensor catalog. Shapes follow PyTorch order (out, in).

mod convert;
mod dit;
mod gguf;
mod lora;
mod quant;

use std::{collections::BTreeMap, fs::File, ops::Range, path::Path, sync::Arc};

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16, slice::HalfFloatSliceExt};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};

pub use gguf::GgmlBlock;
pub use lora::{Layer, Lora, load_lora, load_lora_for_merge, parse_tags};
pub use quant::{Fp8, Int8};

#[derive(Debug)]
struct Tensor {
    dtype: Dtype,
    block: Option<GgmlBlock>,
    shape: Vec<usize>,
    bytes: Range<usize>,
}

/// Clones share the same immutable mapping and parsed catalog. The underlying
/// file must remain immutable and must not be truncated until all clones drop.
#[derive(Clone)]
pub struct Weights {
    data: Arc<Mmap>,
    tensors: Arc<BTreeMap<String, Tensor>>,
}

fn canonical(name: &str) -> String {
    let mut n = name;
    for prefix in [
        "model.diffusion_model.",
        "diffusion_model.",
        "net.",
        "first_stage_model.",
        "vae.",
        "text_encoders.qwen3_06b.",
        "text_encoders.llm.",
        "text_encoder.",
        "cond_stage_model.",
        "transformer.",
    ] {
        if let Some(s) = n.strip_prefix(prefix) {
            n = s;
        }
    }
    if n.starts_with("layers.") || n == "embed_tokens.weight" || n == "norm.weight" {
        return format!("model.{n}");
    }
    n.to_owned()
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: mapping is read-only, its owner lives as long as all returned slices,
        // and callers must keep the on-disk model immutable during use. No pointer
        // casts to aligned floats are made, including for packed/unaligned tensors.
        let data = Arc::new(unsafe { Mmap::map(&file)? });
        if data.starts_with(b"GGUF") {
            let tensors = gguf::parse(&data)
                .with_context(|| format!("invalid GGUF file {}", path.display()))?;
            return Ok(Self {
                data,
                tensors: Arc::new(tensors),
            });
        }
        let (header, meta) = SafeTensors::read_metadata(&data)
            .with_context(|| format!("invalid SafeTensors file {}", path.display()))?;
        let start = 8 + header;
        let mut tensors = BTreeMap::new();
        for (name, info) in meta.tensors() {
            let (a, b) = info.data_offsets;
            let tensor = Tensor {
                dtype: info.dtype,
                block: None,
                shape: info.shape.clone(),
                bytes: start + a..start + b,
            };
            ensure!(
                tensors.insert(canonical(&name), tensor).is_none(),
                "ambiguous tensor after stripping checkpoint prefixes: {name}"
            );
        }
        ensure!(!tensors.is_empty(), "checkpoint contains no tensors");
        Ok(Self {
            data,
            tensors: Arc::new(tensors),
        })
    }

    /// Detect packed matrix storage from the catalog, never from the filename.
    pub fn is_quantized(&self) -> bool {
        self.tensors.values().any(|w| {
            w.shape.len() == 2
                && (w.block.is_some()
                    || matches!(w.dtype, Dtype::I8 | Dtype::F8_E4M3 | Dtype::F8_E5M2))
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        Some(&self.tensors.get(name)?.shape)
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub fn raw(&self, name: &str) -> Result<&[u8]> {
        Ok(&self.data[self.tensor(name)?.bytes.clone()])
    }

    /// Returns a packed GGML quantization layout, or None for plain weights.
    pub fn ggml(&self, name: &str) -> Option<GgmlBlock> {
        self.tensors.get(name)?.block
    }

    /// Gather only the requested embedding rows, preserving order and duplicates.
    pub fn rows(&self, name: &str, ids: &[u32]) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let [rows, cols] = t.shape[..] else {
            bail!("{name}: expected embedding matrix")
        };
        ensure!(rows > 0 && cols > 0, "{name}: empty embedding matrix");
        let values = self.raw(name)?;
        let stride = values.len() / rows;
        let mut out = Vec::new();
        out.try_reserve_exact(
            ids.len()
                .checked_mul(cols)
                .context("embedding length overflow")?,
        )?;
        let row_block = t
            .block
            .filter(|block| cols.is_multiple_of(block.elements()));
        let all = match t.dtype {
            _ if row_block.is_some() => None,
            Dtype::F32 | Dtype::F16 | Dtype::BF16 => None,
            _ => Some(self.f32(name)?),
        };
        for &id in ids {
            let i = id as usize;
            ensure!(
                i < rows,
                "{name}: token index {i} exceeds vocabulary size {rows}"
            );
            let buf = &values[i * stride..(i + 1) * stride];
            if let Some(block) = row_block {
                out.extend(block.decode(buf));
                continue;
            }
            match t.dtype {
                Dtype::F32 => out.extend(
                    buf.as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes),
                ),
                Dtype::BF16 => out.extend(
                    buf.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| bf16::from_le_bytes(b).to_f32()),
                ),
                Dtype::F16 => out.extend(
                    buf.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16::from_le_bytes(b).to_f32()),
                ),
                _ => out.extend_from_slice(
                    &all.as_ref().context("missing embedding data")?[i * cols..(i + 1) * cols],
                ),
            }
        }
        Ok(out)
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let buf = self.raw(name)?;
        if let Some(block) = self.ggml(name) {
            return Ok(block.decode(buf));
        }
        Ok(match self.tensor(name)?.dtype {
            Dtype::BF16 => buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
                .collect(),
            Dtype::F16 => buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b).to_f32())
                .collect(),
            Dtype::F32 => buf
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
            Dtype::F64 => buf
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| f64::from_le_bytes(b) as f32)
                .collect(),
            Dtype::I64 => buf
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| i64::from_le_bytes(b) as f32)
                .collect(),
            Dtype::I32 => buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i32::from_le_bytes(b) as f32)
                .collect(),
            Dtype::F8_E4M3 | Dtype::F8_E5M2 => self.fp8(name)?,
            Dtype::I8 => self.int8(name)?.context("expected int8")?.decode(),
            ty => bail!("{name}: unsupported floating-point conversion from {ty}"),
        })
    }

    pub fn bf16_bytes(&self, name: &str) -> Result<Option<&[u8]>> {
        if self.tensor(name)?.dtype == Dtype::BF16 {
            Ok(Some(self.raw(name)?))
        } else {
            Ok(None)
        }
    }

    pub fn f16(&self, name: &str) -> Result<Vec<f16>> {
        let mut dst = Vec::new();
        self.fill_f16(name, &mut dst)?;
        Ok(dst)
    }

    /// Reuse the destination allocation across consecutive matrix uploads.
    pub fn fill_f16(&self, name: &str, dst: &mut Vec<f16>) -> Result<()> {
        dst.clear();
        match self.tensor(name)?.dtype {
            Dtype::F16 => dst.extend(
                self.raw(name)?
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(f16::from_le_bytes),
            ),
            Dtype::BF16 => convert::bf16_to_f16(self.raw(name)?, dst),
            _ => {
                let values = self.f32(name)?;
                dst.resize(values.len(), f16::ZERO);
                dst.convert_from_f32_slice(&values);
            }
        }
        Ok(())
    }

    pub fn blocks(&self, prefix: &str) -> usize {
        self.names()
            .filter_map(|n| {
                n.strip_prefix(prefix)?
                    .split_once('.')?
                    .0
                    .parse::<usize>()
                    .ok()
            })
            .max()
            .and_then(|v| v.checked_add(1))
            .unwrap_or(0)
    }

    /// Infer architecture from tensor names and measured dimensions, never the filename.
    pub fn inspect(&self) -> Value {
        let mut dtypes = BTreeMap::<String, usize>::new();
        let mut quantization = BTreeMap::<String, usize>::new();
        let mut params = 0usize;
        for (name, t) in self.tensors.iter() {
            let name_dtype = match t.block {
                None => t.dtype.to_string(),
                Some(b) => b.name().to_owned(),
            };
            *dtypes.entry(name_dtype).or_default() += 1;
            if name.ends_with(".comfy_quant") {
                // These small JSON tensors describe the packed weight layout.
                // Never parse arbitrary unbounded tensor payloads as metadata.
                let tag = if t.bytes.len() <= 65536 {
                    serde_json::from_slice::<Value>(&self.data[t.bytes.clone()]).ok()
                } else {
                    None
                };
                let mut format = tag
                    .as_ref()
                    .and_then(|q| q.get("format"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_owned();
                if let Some(tag) = tag {
                    let param = |key: &str| tag.get(key).or_else(|| tag["params"].get(key));
                    if param("convrot").and_then(Value::as_bool) == Some(true) {
                        let group = param("convrot_groupsize")
                            .and_then(Value::as_u64)
                            .unwrap_or(256);
                        format.push_str(&format!("+ConvRot({group})"));
                    }
                }
                *quantization.entry(format).or_default() += 1;
            }
            if !name.ends_with(".comfy_quant") && !name.ends_with("_scale") {
                params += t.shape.iter().product::<usize>();
            }
        }
        let mut components = Vec::new();
        let dim = |name, i| self.shape(name)?.get(i).copied();
        let heads = |d: Option<usize>, hd| d?.checked_div(hd?);
        let depth = self.blocks("blocks.");
        let hidden = dim("x_embedder.proj.1.weight", 0);
        let head_dim = dim("blocks.0.self_attn.q_norm.weight", 0);
        if hidden.is_some()
            && head_dim.is_some()
            && self.shape("final_layer.linear.weight").is_some()
        {
            let version = match (depth, hidden, head_dim) {
                (28, Some(2048), Some(128)) => "standard",
                (40, Some(2048), Some(128)) => "2.9B",
                (52, Some(2048), Some(128)) => "3.8B",
                _ => "unknown",
            };
            components.push(
                json!({"type":"Anima/Cosmos", "version":version, "blocks":depth,
                "hidden":hidden, "head_dim":head_dim, "heads":heads(hidden,head_dim),
                "context_dim":dim("blocks.0.cross_attn.k_proj.weight",1),
                "adapter_blocks":self.blocks("llm_adapter.blocks."),
                "v2_connector":self.names().any(|k|k.starts_with("anima_v2_connector."))}),
            );
        }
        if let Some(shape) = self.shape("model.embed_tokens.weight") {
            let d = dim("model.layers.0.self_attn.q_norm.weight", 0);
            components.push(
                json!({"type":"Qwen", "embedding":shape, "blocks":self.blocks("model.layers."),
                "heads":heads(dim("model.layers.0.self_attn.q_proj.weight",0),d),
                "kv_heads":heads(dim("model.layers.0.self_attn.k_proj.weight",0),d), "head_dim":d}),
            );
        }
        if let Some(shape) = self.shape("decoder.conv1.weight") {
            components
                .push(json!({"type":"VAE", "decoder_input":shape, "latent_channels":shape.get(1)}));
        }
        if self
            .names()
            .any(|k| k.contains("lora_") || k.contains(".lokr_"))
        {
            components.push(json!({"type":"adapter"}));
        }
        let format = if self.data.starts_with(b"GGUF") {
            "GGUF"
        } else {
            "SafeTensors"
        };
        json!({"format":format,"file_bytes":self.data.len(),"tensors":self.tensors.len(),
            "elements":params,"dtypes":dtypes,"comfy_quant":quantization,"components":components})
    }
}
