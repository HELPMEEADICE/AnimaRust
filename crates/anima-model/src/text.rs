use crate::{
    network::{Mat, Network},
    prompt::Tokens,
};
use anima_tensor::{Backend, Op};
use anyhow::Result;

fn frequencies(length: usize, dim: usize, theta: f32) -> Vec<f32> {
    let mut out = vec![0.; length * dim];
    for (pos, row) in out.chunks_exact_mut(dim).enumerate() {
        for i in 0..dim / 2 {
            let phase = pos as f32 / theta.powf((2 * i) as f32 / dim as f32);
            (row[i + dim / 2], row[i]) = phase.sin_cos();
        }
    }
    out
}
impl<B: Backend> Network<B> {
    fn qwen(&self, ids: &[u32]) -> Result<Mat<B>> {
        let mut x = self.tensor(&self.te().rows("model.embed_tokens.weight", ids)?, 1024)?;
        let rope = self.tensor(&frequencies(ids.len(), 128, 1e6), 128)?;
        for i in 0..self.te().blocks("model.layers.") {
            let p = format!("model.layers.{i}");
            let h = self.norm(&x, &format!("{p}.input_layernorm.weight"))?;
            let a = self.attention(
                &h,
                &h,
                &format!("{p}.self_attn"),
                Some((&rope, &rope)),
                false,
                None,
            )?;
            x = self.add(&x, &a)?;
            let h = self.norm(&x, &format!("{p}.post_attention_layernorm.weight"))?;
            let gate = self.linear(&h, &format!("{p}.mlp.gate_proj"))?;
            let up = self.linear(&h, &format!("{p}.mlp.up_proj"))?;
            let act = self.op(Op::Swiglu, &[&gate.data, &up.data], gate.rows, gate.cols)?;
            x = self.add(&x, &self.linear(&act, &format!("{p}.mlp.down_proj"))?)?;
        }
        self.norm(&x, "model.norm.weight")
    }
    pub fn encode(&self, tokens: Tokens, prefix: &str) -> Result<Mat<B>> {
        let Tokens { qwen, t5, weights } = tokens;
        for (name, ids) in [("qwen_ids", &qwen), ("t5_ids", &t5)] {
            self.trace.save(
                &format!("{prefix}{name}"),
                &ids.iter().map(|&i| i as f32).collect::<Vec<_>>(),
            )?;
        }
        let ctx = self.qwen(&qwen)?;
        self.dump(&format!("{prefix}text"), &ctx)?;
        let mut x = self.tensor(&self.dit.rows("llm_adapter.embed.weight", &t5)?, 1024)?;
        let qr = self.tensor(&frequencies(t5.len(), 64, 1e4), 64)?;
        let kr = self.tensor(&frequencies(qwen.len(), 64, 1e4), 64)?;
        for i in 0..self.dit.blocks("llm_adapter.blocks.") {
            let p = format!("llm_adapter.blocks.{i}");
            let h = self.norm(&x, &format!("{p}.norm_self_attn.weight"))?;
            let a = self.attention(
                &h,
                &h,
                &format!("{p}.self_attn"),
                Some((&qr, &qr)),
                false,
                None,
            )?;
            x = self.add(&x, &a)?;
            let h = self.norm(&x, &format!("{p}.norm_cross_attn.weight"))?;
            let a = self.attention(
                &h,
                &ctx,
                &format!("{p}.cross_attn"),
                Some((&qr, &kr)),
                false,
                None,
            )?;
            x = self.add(&x, &a)?;
            let h = self.norm(&x, &format!("{p}.norm_mlp.weight"))?;
            let act = self.unary(Op::Gelu, &self.linear(&h, &format!("{p}.mlp.0"))?)?;
            x = self.add(&x, &self.linear(&act, &format!("{p}.mlp.2"))?)?;
        }
        x = self.norm(
            &self.linear(&x, "llm_adapter.out_proj")?,
            "llm_adapter.norm.weight",
        )?;
        let mut out = self.read(&x)?;
        for (row, w) in out.chunks_exact_mut(1024).zip(weights) {
            for v in row {
                *v *= w;
            }
        }
        out.resize(out.len().max(512 * 1024), 0.);
        self.trace.save(&format!("{prefix}cond"), &out)?;
        self.tensor(&out, 1024)
    }
}
