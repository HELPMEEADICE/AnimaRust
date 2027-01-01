use crate::{
    network::{Mat, Network},
    prompt::Tokens,
};
use anima_tensor::{Backend, Op};
use anyhow::Result;

impl<B: Backend> Network<B> {
    fn text_table(&self, rows: usize, cols: usize, theta: f32) -> Result<Mat<B>> {
        Ok(crate::network::Matrix {
            rows,
            cols,
            data: self.gpu.text_rope(rows, cols, theta)?,
        })
    }
    fn trace_text_layer(trace: bool, index: usize) -> bool {
        trace && (index == 0 || std::env::var_os("ANIMA_TRACE_ALL_TEXT").is_some_and(|v| v == "1"))
    }
    fn qwen(&self, ids: &[u32], trace: bool) -> Result<Mat<B>> {
        let mut x = self.tensor(&self.te().rows("model.embed_tokens.weight", ids)?, 1024)?;
        let rope = self.text_table(ids.len(), 128, 1e6)?;
        for i in 0..self.te().blocks("model.layers.") {
            let p = format!("model.layers.{i}");
            let h = self.norm(&x, &format!("{p}.input_layernorm.weight"))?;
            let a = self.attention(
                &h,
                &h,
                &format!("{p}.self_attn"),
                Some((&rope, &rope)),
                Self::trace_text_layer(trace, i),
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
        self.gpu.profile_label("qwen");
        let trace = prefix.is_empty() && self.projection_trace();
        let ctx = self.qwen(&qwen, trace)?;
        self.dump(&format!("{prefix}text"), &ctx)?;
        self.gpu.profile_label("adapter");
        let mut x = self.tensor(&self.dit.rows("llm_adapter.embed.weight", &t5)?, 1024)?;
        let qr = self.text_table(t5.len(), 64, 1e4)?;
        let kr = self.text_table(qwen.len(), 64, 1e4)?;
        for i in 0..self.dit.blocks("llm_adapter.blocks.") {
            self.gpu.profile_label("adapter.self");
            let p = format!("llm_adapter.blocks.{i}");
            let h = self.norm(&x, &format!("{p}.norm_self_attn.weight"))?;
            let a = self.attention(
                &h,
                &h,
                &format!("{p}.self_attn"),
                Some((&qr, &qr)),
                Self::trace_text_layer(trace, i),
                None,
            )?;
            x = self.add(&x, &a)?;
            self.gpu.profile_label("adapter.cross");
            let h = self.norm(&x, &format!("{p}.norm_cross_attn.weight"))?;
            let a = self.attention(
                &h,
                &ctx,
                &format!("{p}.cross_attn"),
                Some((&qr, &kr)),
                Self::trace_text_layer(trace, i),
                None,
            )?;
            x = self.add(&x, &a)?;
            self.gpu.profile_label("adapter.mlp");
            let h = self.norm(&x, &format!("{p}.norm_mlp.weight"))?;
            let act = self.unary(Op::Gelu, &self.linear(&h, &format!("{p}.mlp.0"))?)?;
            x = self.add(&x, &self.linear(&act, &format!("{p}.mlp.2"))?)?;
        }
        self.gpu.profile_label("adapter.output");
        x = self.norm(
            &self.linear(&x, "llm_adapter.out_proj")?,
            "llm_adapter.norm.weight",
        )?;
        let mut out = self.read(&x)?;
        for (row, w) in out.as_chunks_mut::<1024>().0.iter_mut().zip(weights) {
            for v in row {
                *v *= w;
            }
        }
        out.resize(out.len().max(512 * 1024), 0.);
        self.trace.save(&format!("{prefix}cond"), &out)?;
        self.tensor(&out, 1024)
    }
}
