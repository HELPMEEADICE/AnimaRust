//! Validate the dense Anima block layout before a fused backend binds weights.
use super::{Dtype, Weights};

const BLOCK: &[(&str, &[usize])] = &[
    ("adaln_modulation_cross_attn.1", &[256, 2048]),
    ("adaln_modulation_cross_attn.2", &[6144, 256]),
    ("adaln_modulation_mlp.1", &[256, 2048]),
    ("adaln_modulation_mlp.2", &[6144, 256]),
    ("adaln_modulation_self_attn.1", &[256, 2048]),
    ("adaln_modulation_self_attn.2", &[6144, 256]),
    ("cross_attn.k_norm", &[128]),
    ("cross_attn.k_proj", &[2048, 1024]),
    ("cross_attn.output_proj", &[2048, 2048]),
    ("cross_attn.q_norm", &[128]),
    ("cross_attn.q_proj", &[2048, 2048]),
    ("cross_attn.v_proj", &[2048, 1024]),
    ("mlp.layer1", &[8192, 2048]),
    ("mlp.layer2", &[2048, 8192]),
    ("self_attn.k_norm", &[128]),
    ("self_attn.k_proj", &[2048, 2048]),
    ("self_attn.output_proj", &[2048, 2048]),
    ("self_attn.q_norm", &[128]),
    ("self_attn.q_proj", &[2048, 2048]),
    ("self_attn.v_proj", &[2048, 2048]),
];

fn complete(depth: usize, count: usize, mut matches: impl FnMut(&str, &[usize]) -> bool) -> bool {
    matches!(depth, 28 | 40)
        && count == depth * BLOCK.len()
        && (0..depth).all(|i| {
            BLOCK
                .iter()
                .all(|(name, shape)| matches(&format!("blocks.{i}.{name}.weight"), shape))
        })
}

impl Weights {
    /// Only the 40-block ConvRot256 layout. Require a complete inventory of
    /// 16 signed matrices, their descriptors and FP32 scales, and four BF16
    /// norm weights per block. Non-block tensors stay dense.
    pub fn convrot256_dit(&self) -> bool {
        let depth = self.blocks("blocks.");
        if depth != 40 || self.names().filter(|s| s.starts_with("blocks.")).count() != 40 * 52 {
            return false;
        }
        if !self
            .names()
            .filter(|s| !s.starts_with("blocks."))
            .all(|s| matches!(self.bf16_bytes(s), Ok(Some(_))))
        {
            return false;
        }
        (0..depth).all(|i| {
            BLOCK.iter().all(|(name, shape)| {
                let prefix = format!("blocks.{i}.{name}");
                let key = format!("{prefix}.weight");
                if self.shape(&key) != Some(*shape) {
                    return false;
                }
                if shape.len() == 1 {
                    return matches!(self.bf16_bytes(&key), Ok(Some(_)));
                }
                let scale = self.tensors.get(&format!("{prefix}.weight_scale"));
                scale.is_some_and(|t| t.dtype == Dtype::F32 && t.shape == [shape[0], 1])
                    && matches!(self.int8(&key), Ok(Some(w))
                        if w.group == 256 && w.scales.len() == shape[0]
                            && w.data.len() == shape[0] * shape[1])
            })
        })
    }

    /// Only the dense, bias-free 28/40-block DiT. Position tables live outside
    /// blocks and do not contribute to depth. Checking max(index) alone would
    /// accept a gap or a partially loaded last block.
    pub fn dense_bf16_dit_blocks(&self) -> Option<usize> {
        let depth = self.blocks("blocks.");
        let count = self
            .names()
            .filter(|name| name.starts_with("blocks."))
            .count();
        complete(depth, count, |key, shape| {
            self.tensors
                .get(key)
                .is_some_and(|t| t.block.is_none() && t.dtype == Dtype::BF16 && t.shape == shape)
        })
        .then_some(depth)
    }
}

#[test]
fn complete_dense_blocks_include_every_projection() {
    for depth in [28, 40] {
        let mut visited = std::collections::BTreeSet::new();
        assert!(complete(depth, depth * 20, |key, _| visited.insert(key.to_owned())));
        assert_eq!(visited.len(), depth * 20);
        assert!(visited.contains(&format!("blocks.{}.cross_attn.k_proj.weight", depth - 1)));
        assert!(!complete(depth, depth * 20 + 1, |_, _| true));
        assert!(!complete(depth, depth * 20, |k, _| k != "blocks.17.mlp.layer1.weight"));
    }
    for depth in [0, 27, 29, 39, 41, 52] {
        assert!(!complete(depth, depth * 20, |_, _| true));
    }
}
