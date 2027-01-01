//! The original 512² projection probe duplicates the captured positive branch.
//! Larger BF16 probes consume both CFG branches in their recorded order, with
//! the actual patch count (never the attention kernel's padded row count).
use super::{
    bf,
    block::Grid,
    bytes,
    lt::{Dtype, Session, Trial},
};
use anima_loader::Weights;
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaStream;
use half::{bf16, f16};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

pub struct Fixture<'a> {
    pub weights: Weights,
    dir: &'a Path,
    dtype: Dtype,
    info: Value,
    grid: Grid,
}

impl<'a> Fixture<'a> {
    pub fn new(dir: &'a Path, dtype: Dtype) -> Result<Self> {
        Self::open(dir, dtype, false)
    }

    fn open(dir: &'a Path, dtype: Dtype, tuning: bool) -> Result<Self> {
        let report: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let model = report["models"][0].as_str().context("missing model")?;
        ensure!(
            report["profile"]
                == match dtype {
                    Dtype::BF16 => "default",
                    Dtype::FP16 => "fp16",
                }
                && report["sm"] == json!([8, 9])
                && report["args"]["lora"] == json!([]),
            "expected an SM89 trace matching the requested dtype"
        );
        let dimension = |key: &str| {
            report["args"][key]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .with_context(|| format!("invalid {key}"))
        };
        let grid = Grid::checked(dimension("width")?, dimension("height")?)?;
        let info = if grid == Grid::REFERENCE {
            serde_json::from_slice(&fs::read(dir.join("diag/tensors.json"))?)?
        } else {
            ensure!(
                tuning && matches!(dtype, Dtype::BF16),
                "only --tune-bf16 supports larger projection fixtures"
            );
            const MANIFEST: &str = "diag/block/manifest.json";
            ensure!(
                report["block_inputs"]["manifest"] == MANIFEST
                    && report["args"]["model"] == model
                    && report["args"]["serial"].as_bool() == Some(false)
                    && report["attention"]["dit"] == "attention_sage",
                "expected a batched Sage --block-inputs capture"
            );
            let block: Value = serde_json::from_slice(&fs::read(dir.join(MANIFEST))?)?;
            ensure!(
                block["step"] == 1
                    && block["profile"] == report["profile"]
                    && block["attention"] == report["attention"]["dit"]
                    && block["storage"] == "little-endian contiguous, original dtype"
                    && block["cfg"] == report["cfg_batches"][0]
                    && (block["cfg"] == json!([1, 0]) || block["cfg"] == json!([0, 1])),
                "invalid first-step CFG block capture"
            );
            block
        };
        Ok(Self {
            weights: Weights::open(Path::new(model))?,
            dir,
            dtype,
            info,
            grid,
        })
    }
    pub fn activation(&self, name: &str, width: usize) -> Result<Vec<u16>> {
        if self.grid != Grid::REFERENCE {
            let count = block_len(self.grid, name, width, &self.info["tensors"][name])?;
            return bf(&self.dir.join("diag/block"), name, count);
        }
        let name = format!("dit.blocks.0.{name}");
        ensure!(
            self.info["dtypes"][&name] == format!("torch.{}", self.dtype.name())
                && self.info["shapes"][&name]
                    == if name.starts_with("dit.blocks.0.mlp.") {
                        json!([1, 1, 32, 32, width])
                    } else {
                        json!([1, 1024, width])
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

fn block_len(grid: Grid, name: &str, width: usize, info: &Value) -> Result<usize> {
    // Bound the channel count before computing either the strides or byte size.
    // Grid::checked restricts each branch to at most 4096 rows.
    ensure!(matches!(width, 2048 | 8192), "invalid projection width");
    let tokens = grid.tokens();
    let branch = tokens * width;
    let (shape, stride) = if name.starts_with("mlp.") {
        let cols = grid.cols();
        (
            json!([2, 1, tokens / cols, cols, width]),
            json!([branch, branch, cols * width, width, 1]),
        )
    } else {
        (json!([2, tokens, width]), json!([branch, width, 1]))
    };
    ensure!(
        info["dtype"] == "bfloat16"
            && info["shape"] == shape
            && info["source_stride"] == stride
            && info["bytes"] == 4 * branch,
        "wrong block metadata for {name}"
    );
    Ok(2 * branch)
}

pub fn tune(stream: &Arc<CudaStream>, root: &Path, dtype: Dtype) -> Result<()> {
    let trace = Fixture::open(root, dtype, true)?;
    let legacy = trace.grid == Grid::REFERENCE;
    let m = 2 * trace.grid.tokens();
    let captured = if legacy { m / 2 } else { m };
    if !legacy {
        // The three separate projections and the packed QKV trial below
        // share the same input. Verify this on the complete captured batch.
        let query = trace.activation("self_attn.q_proj.in", 2048)?;
        for name in ["self_attn.k_proj.in", "self_attn.v_proj.in"] {
            ensure!(
                query == trace.activation(name, 2048)?,
                "self-attention input differs for {name}"
            );
        }
    }
    let mut lt = Session::new(stream)?;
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
        let mut expected = vec![0; captured * cols];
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
        let mut input = trace.activation(input, k)?;
        if legacy {
            input.extend_from_within(..);
            expected.extend_from_within(..);
        }
        let x = stream.clone_htod(&input)?;
        let weight = stream.clone_htod(&w)?;
        lt.project(
            &x,
            &weight,
            [m, cols, k],
            dtype,
            Some(Trial {
                case,
                expected: &expected,
            }),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projections_require_both_unpadded_branches() {
        for (w, h, rows) in [(768, 768, 4608usize), (1024, 1024, 8192), (832, 1216, 7904)] {
            let grid = Grid::checked(w, h).unwrap();
            let tokens = rows / 2;
            let mut info = json!({
                "dtype": "bfloat16",
                "shape": [2, tokens, 2048],
                "source_stride": [tokens * 2048, 2048, 1],
                "bytes": rows * 2048 * 2,
            });
            let check = |info: &Value| block_len(grid, "self_attn.q_proj.in", 2048, info);
            assert_eq!(check(&info).unwrap(), rows * 2048);
            info["shape"] = json!([1, tokens, 2048]);
            assert!(check(&info).is_err());
            info["shape"] = json!([2, tokens.next_multiple_of(128), 2048]);
            assert_eq!(check(&info).is_ok(), tokens.is_multiple_of(128));
        }
    }

    #[test]
    fn mlp_requires_matching_patch_orientation_and_bf16() {
        let mut info = json!({
            "dtype": "bfloat16",
            "shape": [2, 1, 76, 52, 8192],
            "source_stride": [3952 * 8192, 3952 * 8192, 52 * 8192, 8192, 1],
            "bytes": 7904 * 8192 * 2,
        });
        let grid = Grid::checked(832, 1216).unwrap();
        let transposed = Grid::checked(1216, 832).unwrap();
        let check = |grid, info: &Value| block_len(grid, "mlp.activation", 8192, info);
        assert_eq!(check(grid, &info).unwrap(), 7904 * 8192);
        assert!(check(transposed, &info).is_err());
        info["dtype"] = json!("float16");
        assert!(check(grid, &info).is_err());
    }
}
