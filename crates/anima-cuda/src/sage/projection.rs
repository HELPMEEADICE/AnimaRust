//! One captured positive branch. Duplicate it to test Forge's original
//! two-row CFG geometry. Only the first self attention has identical branches.
use super::{
    bytes,
    lt::{Dtype, Session, Trial},
};
use anima_loader::Weights;
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaStream;
use half::{bf16, f16};
use serde_json::Value;
use std::{fs, path::Path, sync::Arc};

pub struct Fixture<'a> {
    pub weights: Weights,
    dir: &'a Path,
    dtype: Dtype,
    info: Value,
}

impl<'a> Fixture<'a> {
    pub fn new(dir: &'a Path, dtype: Dtype) -> Result<Self> {
        let report: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let model = report["models"][0].as_str().context("missing model")?;
        ensure!(
            report["profile"]
                == match dtype {
                    Dtype::BF16 => "default",
                    Dtype::FP16 => "fp16",
                }
                && report["sm"] == serde_json::json!([8, 9])
                && report["args"]["lora"] == serde_json::json!([])
                && report["args"]["width"] == 512
                && report["args"]["height"] == 512,
            "expected an SM89 trace matching the requested dtype"
        );
        Ok(Self {
            weights: Weights::open(Path::new(model))?,
            dir,
            dtype,
            info: serde_json::from_slice(&fs::read(dir.join("diag/tensors.json"))?)?,
        })
    }
    pub fn activation(&self, name: &str, width: usize) -> Result<Vec<u16>> {
        let name = format!("dit.blocks.0.{name}");
        ensure!(
            self.info["dtypes"][&name] == format!("torch.{}", self.dtype.name())
                && self.info["shapes"][&name]
                    == if name.starts_with("dit.blocks.0.mlp.") {
                        serde_json::json!([1, 1, 32, 32, width])
                    } else {
                        serde_json::json!([1, 1024, width])
                    },
            "wrong metadata for {name}"
        );
        let raw = bytes(&self.dir.join("diag"), &name, 1024 * width * 4)?;
        let mut data = Vec::with_capacity(1024 * width);
        for s in raw.as_chunks::<4>().0 {
            let x = f32::from_le_bytes(*s);
            let (bits, back) = match self.dtype {
                Dtype::BF16 => {
                    let h = bf16::from_f32(x);
                    (h.to_bits(), h.to_f32())
                }
                Dtype::FP16 => {
                    let h = f16::from_f32(x);
                    (h.to_bits(), h.to_f32())
                }
            };
            ensure!(
                x.is_finite() && x.to_bits() == back.to_bits(),
                "{name} is not lossless"
            );
            data.push(bits);
        }
        Ok(data)
    }
    pub fn weight(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        let key = format!("blocks.0.{name}.weight");
        ensure!(
            self.weights.shape(&key) == Some(shape),
            "wrong shape for {key}"
        );
        let data = match self.dtype {
            Dtype::BF16 => self
                .weights
                .bf16_bytes(&key)?
                .context("BF16 weights required")?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|x| u16::from_le_bytes(*x))
                .collect(),
            Dtype::FP16 => self
                .weights
                .f16(&key)?
                .into_iter()
                .map(f16::to_bits)
                .collect(),
        };
        Ok(data)
    }
}
pub fn tune(stream: &Arc<CudaStream>, root: &Path, dtype: Dtype) -> Result<()> {
    let mut lt = Session::new(stream)?;
    let trace = Fixture::new(root, dtype)?;
    for (case, input, projections, k, n) in [
        (
            "self.q",
            "self_attn.q_proj.in",
            &["self_attn.q_proj"][..],
            2048,
            2048,
        ),
        (
            "self.k",
            "self_attn.q_proj.in",
            &["self_attn.k_proj"],
            2048,
            2048,
        ),
        (
            "self.v",
            "self_attn.q_proj.in",
            &["self_attn.v_proj"],
            2048,
            2048,
        ),
        (
            "self.qkv",
            "self_attn.q_proj.in",
            &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            2048,
            2048,
        ),
        (
            "self.out",
            "self_attn.output_proj.in",
            &["self_attn.output_proj"],
            2048,
            2048,
        ),
        (
            "cross.q",
            "cross_attn.q_proj.in",
            &["cross_attn.q_proj"],
            2048,
            2048,
        ),
        (
            "cross.out",
            "cross_attn.output_proj.in",
            &["cross_attn.output_proj"],
            2048,
            2048,
        ),
        ("mlp.up", "mlp.layer1.in", &["mlp.layer1"], 2048, 8192),
        ("mlp.down", "mlp.activation", &["mlp.layer2"], 8192, 2048),
    ] {
        let cols = projections.len() * n;
        let mut w = Vec::with_capacity(cols * k);
        let mut expected = vec![0; 1024 * cols];
        for (index, key) in projections.iter().enumerate() {
            w.extend(trace.weight(key, &[n, k])?);
            let reference = trace.activation(key, n)?;
            for (out, row) in expected
                .chunks_exact_mut(cols)
                .zip(reference.chunks_exact(n))
            {
                out[index * n..(index + 1) * n].copy_from_slice(row);
            }
        }
        let input = trace.activation(input, k)?.repeat(2);
        let x = stream.clone_htod(&input)?;
        let weight = stream.clone_htod(&w)?;
        expected.extend_from_within(..);
        lt.project(
            &x,
            &weight,
            [2048, cols, k],
            dtype,
            Some(Trial {
                case,
                expected: &expected,
            }),
        )?;
    }
    Ok(())
}
