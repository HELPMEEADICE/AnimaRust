//! Wan 2.1 / Qwen Image single-frame causal decoder. Tiled im2col bounds
//! scratch memory without introducing tile boundaries into the receptive field.
use crate::network::{Mat, Matrix, Network};
use anima_tensor::{Backend, Op};
use anyhow::{Context, Result, ensure};
use half::f16;

const MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
const STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.916,
];

impl<B: Backend> Network<B> {
    fn conv(&self, x: &Mat<B>, p: &str, (h, w): (usize, usize), factor: usize) -> Result<Mat<B>> {
        let name = format!("{p}.weight");
        let vae = self.decoder();
        let shape = vae
            .shape(&name)
            .with_context(|| format!("missing convolution {name}"))?;
        let (n, c, t, r) = match *shape {
            [n, c, t, r, s] if r == s && (t == 1 || t == 3) => (n, c, t, r),
            [n, c, r, s] if r == s => (n, c, 1, r),
            _ => anyhow::bail!("invalid convolution {name} {shape:?}"),
        };
        ensure!(
            x.cols == c && x.rows == h * w && matches!(r, 1 | 3) && n > 0,
            "{name} shape mismatch"
        );
        let kernel = self.cached(&name, || {
            // Frame zero observes only the last temporal slice, all history is zero.
            let raw = vae.f16(&name)?;
            let mut buf = vec![f16::ZERO; n * c * r * r];
            for i in 0..n {
                for j in 0..c {
                    for s in 0..r * r {
                        buf[(i * r * r + s) * c + j] = raw[((i * c + j) * t + t - 1) * r * r + s];
                    }
                }
            }
            self.gpu.weight(&buf)
        })?;
        if r == 1 {
            return self.bias(self.gemm(x, &kernel, n)?, p);
        }
        let pixels = h * w * factor * factor;
        let tile = if self.stream { 4096 } else { 16384 };
        let mut chunks = vec![];
        for offset in (0..pixels).step_by(tile) {
            let rows = (pixels - offset).min(tile);
            let col = self.op(
                Op::Im2Col {
                    h,
                    w,
                    c,
                    factor,
                    offset,
                },
                &[&x.data],
                rows,
                9 * c,
            )?;
            let y = self.gemm(&col, &kernel, n)?;
            if pixels <= tile {
                return self.bias(y, p);
            }
            chunks.push((y.data, rows * n));
        }
        let parts = chunks.iter().map(|(a, n)| (a, *n)).collect::<Vec<_>>();
        let data = self.gpu.concat(&parts)?;
        drop(chunks);
        self.bias(
            Matrix {
                data,
                rows: pixels,
                cols: n,
            },
            p,
        )
    }
    fn act(&self, x: &Mat<B>, p: &str) -> Result<Mat<B>> {
        self.unary(Op::Silu, &self.norm(x, &format!("{p}.gamma"))?)
    }
    fn resnet(&self, x: &Mat<B>, p: &str, hw: (usize, usize)) -> Result<Mat<B>> {
        let a = self.act(x, &format!("{p}.residual.0"))?;
        let a = self.conv(&a, &format!("{p}.residual.2"), hw, 1)?;
        let a = self.act(&a, &format!("{p}.residual.3"))?;
        let a = self.conv(&a, &format!("{p}.residual.6"), hw, 1)?;
        if a.cols == x.cols {
            self.add(&a, x)
        } else {
            self.add(&a, &self.conv(x, &format!("{p}.shortcut"), hw, 1)?)
        }
    }
    fn spatial_attention(&self, x: &Mat<B>, hw: (usize, usize)) -> Result<Mat<B>> {
        let norm = self.norm(x, "decoder.middle.1.norm.gamma")?;
        let qkv = self.conv(&norm, "decoder.middle.1.to_qkv", hw, 1)?;
        let split = |start| {
            self.op(
                Op::Slice {
                    stride: qkv.cols,
                    start,
                    width: x.cols,
                },
                &[&qkv.data],
                x.rows,
                x.cols,
            )
        };
        let (q, k, v) = (split(0)?, split(x.cols)?, split(2 * x.cols)?);
        let a = self.op(
            Op::Attention {
                q: x.rows,
                k: x.rows,
                heads: 1,
                kv: 1,
                dim: x.cols,
                causal: false,
            },
            &[&q.data, &k.data, &v.data],
            x.rows,
            x.cols,
        )?;
        self.add(x, &self.conv(&a, "decoder.middle.1.proj", hw, 1)?)
    }
    pub fn decode(&self, z: &[f32], mut h: usize, mut w: usize) -> Result<Vec<f32>> {
        let mut hwc = vec![0.; h * w * 16];
        for (i, row) in hwc.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            for c in 0..16 {
                row[c] = z[c * h * w + i] * STD[c] + MEAN[c];
            }
        }
        let x = self.conv(&self.tensor(&hwc, 16)?, "conv2", (h, w), 1)?;
        let x = self.conv(&x, "decoder.conv1", (h, w), 1)?;
        let x = self.resnet(&x, "decoder.middle.0", (h, w))?;
        let x = self.spatial_attention(&x, (h, w))?;
        let mut x = self.resnet(&x, "decoder.middle.2", (h, w))?;
        for i in 0..15 {
            let p = format!("decoder.upsamples.{i}");
            if i % 4 == 3 {
                x = self.conv(&x, &format!("{p}.resample.1"), (h, w), 2)?;
                h *= 2;
                w *= 2;
            } else {
                x = self.resnet(&x, &p, (h, w))?;
            }
        }
        x = self.act(&x, "decoder.head.0")?;
        let y = self.conv(&x, "decoder.head.2", (h, w), 1)?;
        ensure!(y.cols == 3, "expected RGB channels");
        self.read(&y)
    }
}
