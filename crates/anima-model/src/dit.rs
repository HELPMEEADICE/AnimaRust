//! Single-frame Cosmos Predict2 denoiser. Patch input and output layouts differ.
use crate::network::{Mat, Network};
use anima_tensor::{Backend, Op};
use anyhow::{Result, ensure};
use half::f16;

fn patchify(z: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut patches = vec![0.; h * w * 68];
    for p in 0..h * w {
        for c in 0..16 {
            for j in 0..4 {
                let ix = (c * 2 * h + 2 * (p / w) + j / 2) * 2 * w + 2 * (p % w) + j % 2;
                patches[68 * p + 4 * c + j] = z[ix];
            }
        }
    }
    patches
}
fn unpatchify(v: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut z = vec![0.; h * w * 64];
    for p in 0..h * w {
        for j in 0..4 {
            for c in 0..16 {
                let ix = (c * 2 * h + 2 * (p / w) + j / 2) * 2 * w + 2 * (p % w) + j % 2;
                z[ix] = v[p * 64 + j * 16 + c];
            }
        }
    }
    z
}

pub(crate) fn spatial_rope(h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0.; h * w * 128];
    // Forge rounds the exponent, power and reciprocal separately to half.
    let half = |x: f32| f16::from_f32(x).to_f32();
    let theta = 10000. * 4f32.powf(42. / 40.);
    let freq: Vec<_> = (0..21)
        .map(|i| half(1. / half(theta.powf(half(i as f32 / 21.)))))
        .collect();
    for (i, row) in out.chunks_exact_mut(128).enumerate() {
        row[..22].fill(1.);
        for (offset, coord) in [(22, i / w), (43, i % w)] {
            for (j, &f) in freq.iter().enumerate() {
                (row[offset + j + 64], row[offset + j]) = (coord as f32 * f).sin_cos();
            }
        }
    }
    out
}
fn timestep(t: f32) -> Vec<f32> {
    let mut emb = vec![0.; 2048];
    for i in 0..1024 {
        let angle = t * (-10000f32.ln() * i as f32 / 1024.).exp();
        (emb[i + 1024], emb[i]) = angle.sin_cos();
    }
    emb
}
pub(crate) struct Branch<'a, B: Backend> {
    pub context: &'a Mat<B>,
    pub kv: Option<crate::network::Kv<B>>,
}

impl<B: Backend> Network<B> {
    fn modulation(&self, t: &Mat<B>, global: &Mat<B>, prefix: &str) -> Result<Mat<B>> {
        let down = self.linear(t, &format!("{prefix}.1"))?;
        let local = self.linear(&down, &format!("{prefix}.2"))?;
        self.op(
            Op::Add {
                width: local.cols,
                alpha: 1.,
            },
            &[&local.data, &global.data],
            1,
            local.cols,
        )
    }
    pub fn predict(
        &self,
        latent: &[f32],
        t: f32,
        branches: &mut [Branch<'_, B>],
        (h, w): (usize, usize),
        rope: &Mat<B>,
        trace: bool,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(latent.len() == h * w * 64, "invalid latent");
        ensure!(
            (1..=2).contains(&branches.len()),
            "invalid CFG branch count"
        );
        let input = self.linear(
            &self.tensor(&patchify(latent, h, w), 68)?,
            "x_embedder.proj.1",
        )?;
        let mut states = vec![input];
        let time = self.tensor(&timestep(t), 2048)?;
        let down = self.linear(&time, "t_embedder.1.linear_1")?;
        let global = self.linear(&self.unary(Op::Silu, &down)?, "t_embedder.1.linear_2")?;
        let time = self.unary(Op::Silu, &self.norm(&time, "t_embedding_norm.weight")?)?;
        for i in 0..self.dit.blocks("blocks.") {
            let block = format!("blocks.{i}");
            for sub in ["self_attn", "cross_attn", "mlp"] {
                let m =
                    self.modulation(&time, &global, &format!("{block}.adaln_modulation_{sub}"))?;
                // Until the first cross-attention the two states are identical.
                // They share immutable input and modulation on the same stream.
                if i == 0 && sub == "cross_attn" && branches.len() == 2 {
                    states.push(states[0].clone());
                }
                let p = format!("{block}.{sub}");
                for (x, branch) in states.iter_mut().zip(branches.iter_mut()) {
                    let y = self.op(
                        Op::Ada { width: x.cols },
                        &[&x.data, &m.data],
                        x.rows,
                        x.cols,
                    )?;
                    let out = match sub {
                        "self_attn" => {
                            self.attention(&y, &y, &p, Some((rope, rope)), trace && i == 0, None)?
                        }
                        "cross_attn" => {
                            self.attention(&y, branch.context, &p, None, false, branch.kv.as_mut())?
                        }
                        _ => {
                            let act =
                                self.unary(Op::Gelu, &self.linear(&y, &format!("{p}.layer1"))?)?;
                            self.linear(&act, &format!("{p}.layer2"))?
                        }
                    };
                    ensure!(out.cols == x.cols, "invalid block output");
                    *x = self.op(
                        Op::Gate { width: x.cols },
                        &[&x.data, &out.data, &m.data],
                        x.rows,
                        x.cols,
                    )?;
                }
            }
            if trace {
                self.dump(&format!("block{i}"), &states[0])?;
            }
        }
        let m = self.modulation(&time, &global, "final_layer.adaln_modulation")?;
        states
            .into_iter()
            .map(|x| {
                let x = self.op(
                    Op::Ada { width: x.cols },
                    &[&x.data, &m.data],
                    x.rows,
                    x.cols,
                )?;
                let y = self.linear(&x, "final_layer.linear")?;
                ensure!(y.cols == 64, "unexpected patch output dimension");
                Ok(unpatchify(&self.read(&y)?, h, w))
            })
            .collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn asymmetric_patches() {
        let z: Vec<_> = (0..384).map(|n| n as f32).collect();
        let p = patchify(&z, 2, 3);
        assert_eq!(&p[..8], &[0., 1., 6., 7., 24., 25., 30., 31.]);
        assert_eq!(&p[64..68], &[0.; 4]);
        assert_eq!(&unpatchify(&z, 2, 3)[..6], &[0., 16., 64., 80., 128., 144.]);
    }
    #[test]
    fn axes() {
        let v = spatial_rope(3, 2);
        assert_eq!(v[128 + 22], 1.);
        assert_eq!(v[128 + 43], 1f32.cos());
        assert_eq!(v[256 + 22], 1f32.cos());
    }
}
