//! Fixed-input DiT validation. The residual, time conditioning and text
//! context are the only inputs to the block stack. Compare on readback only.
use super::{
    Mode, Shape, bf, bytes, chain, check, config, execute,
    lt::{Dtype, Session},
    norm,
    projection::Fixture,
};
use anyhow::{Context, Result, ensure};
use cudarc::{
    driver::*,
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::{path::Path, sync::Arc};

type Buf = CudaSlice<u16>;
const IMAGE: usize = 2048 * 2048;
const SOURCE: &str = concat!(
    include_str!("../../../../kernels/cuda/inference.cu"),
    "\n",
    include_str!("../../../../kernels/cuda/normalization.cu"),
    "\n",
    include_str!("block.cu")
);

struct Block<'a> {
    stream: &'a Arc<CudaStream>,
    sage: &'a Arc<CudaModule>,
    ops: Arc<CudaModule>,
    table: CudaSlice<f32>,
    fx: Fixture<'a>,
    lt: Session,
    root: &'a Path,
    index: usize,
    errors: usize,
}

impl Block<'_> {
    fn weights(&self, name: &str, shape: &[usize]) -> Result<Buf> {
        let key = format!("blocks.{}.{name}.weight", self.index);
        let w = &self.fx.weights;
        ensure!(w.shape(&key) == Some(shape), "invalid {key} shape");
        let raw = w.bf16_bytes(&key)?.context("BF16 weights required")?;
        let words: Vec<_> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| u16::from_le_bytes(*s))
            .collect();
        Ok(self.stream.clone_htod(&words)?)
    }
    fn linear(&mut self, x: &Buf, name: &str, k: usize, n: usize) -> Result<Buf> {
        let w = self.weights(name, &[n, k])?;
        self.lt
            .project(x, &w, [x.len() / k, n, k], Dtype::BF16, None)
    }
    fn compare(&mut self, key: &str, x: &Buf) -> Result<()> {
        if self.index == 0 {
            self.errors += check(
                &self.root.join("diag/block"),
                key,
                self.stream.clone_dtoh(x)?.into_iter().map(u16::to_le_bytes),
            )?;
        }
        Ok(())
    }
    fn unary(&self, x: &Buf, gelu: bool) -> Result<Buf> {
        ensure!(
            x.len() == if gelu { IMAGE * 4 } else { 4096 },
            "invalid activation"
        );
        let f = self.ops.load_function("unary_b")?;
        let mut y = self.stream.alloc_zeros(x.len())?;
        // SAFETY: 256 divides both lengths. One thread per unique
        // BF16 element. Private aligned buffers share the engine stream,
        // which orders each launch before use or release of its results.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(x)
                .arg(&mut y)
                .arg(&i32::from(gelu))
                .launch(config(x.len() / 256, 1, 1, 256))?;
        }
        Ok(y)
    }
    fn modulation(&mut self, time: &Buf, global: &Buf, part: &str) -> Result<Buf> {
        let key = format!("adaln_modulation_{part}");
        let down = self.linear(time, &format!("{key}.1"), 2048, 256)?;
        let local = self.linear(&down, &format!("{key}.2"), 256, 6144)?;
        self.compare(&format!("{part}.modulation.0"), time)?;
        self.compare(&format!("{part}.modulation.1"), &down)?;
        self.compare(&format!("{part}.modulation.2"), &local)?;
        let mut y = self.stream.alloc_zeros(2 * 6144)?;
        ensure!(
            local.len() == 12288 && global.len() == 12288,
            "invalid modulation"
        );
        let f = self.ops.load_function("add_b")?;
        // SAFETY: equal lengths, exact grid, disjoint BF16 allocations.
        // Stream guards keep aligned inputs and output live until completion.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(&local)
                .arg(global)
                .arg(&mut y)
                .arg(&6144i32)
                .launch(config(48, 1, 1, 256))?;
        }
        self.compare(&format!("{part}.modulation"), &y)?;
        Ok(y)
    }
    fn ada(&mut self, x: &Buf, m: &Buf, part: &str) -> Result<Buf> {
        ensure!(
            x.len() == IMAGE && m.len() == 12288,
            "invalid modulation operands"
        );
        let f = self.ops.load_function("ada_b")?;
        let mut n = self.stream.alloc_zeros(IMAGE)?;
        let mut y = self.stream.alloc_zeros(IMAGE)?;
        // SAFETY: one block per 2048-column row, four warps and 1024 rows
        // per conditioning vector. Aligned nonaliasing buffers live through
        // ordered launches. The CUDA barriers protect shared partial sums.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(x)
                .arg(m)
                .arg(&mut n)
                .arg(&mut y)
                .arg(&6144i32)
                .launch(config(2048, 1, 1, 128))?;
        }
        self.compare(&format!("{part}.norm"), &n)?;
        self.compare(&format!("{part}.ada"), &y)?;
        Ok(y)
    }
    fn gate(&self, x: &Buf, z: &Buf, m: &Buf) -> Result<Buf> {
        ensure!(
            x.len() == IMAGE && z.len() == IMAGE && m.len() == 12288,
            "invalid gate operands"
        );
        let f = self.ops.load_function("gate_b")?;
        let mut y = self.stream.alloc_zeros(IMAGE)?;
        // SAFETY: each thread writes one aligned BF16 value. Gate indices
        // are in the last 2048 columns of each modulation. Disjoint buffers
        // belong to one stream, which orders accesses before reclamation.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(x)
                .arg(z)
                .arg(m)
                .arg(&mut y)
                .launch(config(IMAGE / 256, 1, 1, 256))?;
        }
        Ok(y)
    }
    fn cross(&mut self, x: &Buf, context: &Buf) -> Result<chain::Inputs> {
        let mut project = |key: &str, length: usize, norm: bool| -> Result<Buf> {
            let (input, k) = if key == "q" {
                (x, 2048)
            } else {
                (context, 1024)
            };
            let name = format!("cross_attn.{key}_proj");
            let a = self.linear(input, &name, k, 2048)?;
            self.compare(&name, &a)?;
            let gamma = if norm {
                self.weights(&format!("cross_attn.{key}_norm"), &[128])?
            } else {
                self.stream.alloc_zeros(128)?
            };
            ensure!(
                a.len() == 2 * length * 2048 && gamma.len() == 128,
                "invalid cross projection"
            );
            let mut y = self.stream.alloc_zeros(a.len())?;
            let f = self.ops.load_function("cross_b")?;
            // SAFETY: each warp owns one complete row of 128 BF16 channels.
            // Gamma is a complete 128-vector. NHD to HND is bijective.
            // Aligned stream-owned allocations do not alias, and cudarc
            // orders their release after use, including during unwinding.
            unsafe {
                self.stream
                    .launch_builder(&f)
                    .arg(&a)
                    .arg(&gamma)
                    .arg(&mut y)
                    .arg(&(length as i32))
                    .arg(&i32::from(norm))
                    .launch(config(8 * length, 1, 1, 128))?;
            }
            Ok(y)
        };
        Ok([
            project("q", 1024, true)?,
            project("k", 512, true)?,
            project("v", 512, false)?,
        ])
    }
    fn spatial(&mut self, x: &Buf) -> Result<chain::Inputs> {
        let mut all = Vec::with_capacity(3 * 2048 * 2048);
        for key in ["q", "k", "v"] {
            let name = format!("blocks.{}.self_attn.{key}_proj.weight", self.index);
            ensure!(
                self.fx.weights.shape(&name) == Some(&[2048, 2048]),
                "invalid QKV shape"
            );
            let raw = self
                .fx
                .weights
                .bf16_bytes(&name)?
                .context("expected BF16 QKV")?;
            all.extend(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| u16::from_le_bytes(*s)),
            );
        }
        let w = self.stream.clone_htod(&all)?;
        let packed = self
            .lt
            .project(x, &w, [2048, 6144, 2048], Dtype::BF16, None)?;
        if self.index == 0 {
            let data = self.stream.clone_dtoh(&packed)?;
            for (i, key) in ["q", "k", "v"].iter().enumerate() {
                let mut values = Vec::with_capacity(IMAGE);
                for row in data.chunks_exact(6144) {
                    values.extend_from_slice(&row[i * 2048..(i + 1) * 2048]);
                }
                self.errors += check(
                    &self.root.join("diag/block"),
                    &format!("self_attn.{key}_proj"),
                    values.into_iter().map(u16::to_le_bytes),
                )?;
            }
        }
        chain::inputs(
            self.sage,
            &packed,
            &self.weights("self_attn.q_norm", &[128])?,
            &self.weights("self_attn.k_norm", &[128])?,
            &self.table,
        )
    }
    fn attention(&mut self, x: &Buf, context: &Buf, part: &str) -> Result<Buf> {
        let spatial = part == "self_attn";
        let qkv = if spatial {
            self.spatial(x)?
        } else {
            self.cross(x, context)?
        };
        let dir = self
            .root
            .join("diag/sage")
            .join(if spatial { "self" } else { "cross" });
        let reference = (self.index == 0).then_some(dir.as_path());
        if let Some(dir) = reference {
            for (name, buf) in ["q", "k", "v"].into_iter().zip(&qkv) {
                self.errors += check(
                    dir,
                    name,
                    self.stream
                        .clone_dtoh(buf)?
                        .into_iter()
                        .map(u16::to_le_bytes),
                )?;
            }
        }
        let shape = Shape::checked(2, 1024, if spatial { 1024 } else { 512 })?;
        let (hnd, errors) = execute(self.sage, reference, shape, Mode::Check, qkv.each_ref())?;
        self.errors += errors;
        let nhd = chain::transpose(self.sage, &hnd, false)?;
        self.compare(&format!("{part}.output_proj.in"), &nhd)?;
        self.linear(&nhd, &format!("{part}.output_proj"), 2048, 2048)
    }
    fn mlp(&mut self, x: &Buf) -> Result<Buf> {
        let up = self.linear(x, "mlp.layer1", 2048, 8192)?;
        self.compare("mlp.layer1", &up)?;
        let y = self.unary(&up, true)?;
        self.compare("mlp.activation", &y)?;
        self.linear(&y, "mlp.layer2", 8192, 2048)
    }
    fn run(&mut self, mut x: Buf, time: &Buf, global: &Buf, context: &Buf) -> Result<Buf> {
        for part in ["self_attn", "cross_attn", "mlp"] {
            let m = self.modulation(time, global, part)?;
            let a = self.ada(&x, &m, part)?;
            let z = if part == "mlp" {
                self.mlp(&a)?
            } else {
                self.attention(&a, context, part)?
            };
            self.compare(&format!("{part}.out"), &z)?;
            x = self.gate(&x, &z, &m)?;
            self.compare(&format!("{part}.after_gate"), &x)?;
        }
        let values = self.stream.clone_dtoh(&x)?;
        let key = format!("block{}", self.index);
        let data = bytes(self.root, &key, IMAGE * 2)?;
        let bad = values[IMAGE / 2..]
            .iter()
            .zip(data.as_chunks::<4>().0)
            .filter(|(a, b)| (u32::from(**a) << 16) != u32::from_le_bytes(**b))
            .count();
        println!("{key} mismatches={bad}/{}", IMAGE / 2);
        self.errors += bad;
        Ok(x)
    }
}

pub fn validate(
    stream: &Arc<CudaStream>,
    sage: &Arc<CudaModule>,
    root: &Path,
    count: usize,
) -> Result<()> {
    let fx = Fixture::new(root, Dtype::BF16)?;
    let dir = root.join("diag/block");
    let read = |name, len| -> Result<Buf> { Ok(stream.clone_htod(&bf(&dir, name, len)?)?) };
    let context = read("context", 1024 * 1024)?;
    let global = read("global", 12288)?;
    let t = read("t_embedding_norm", 4096)?;
    let mut x = read("x_embedder", IMAGE)?;
    // SAFETY: only the development host's trusted CUDA toolkit is probed.
    ensure!(
        unsafe { cudarc::nvrtc::sys::is_culib_present() },
        "block diagnostic requires NVRTC"
    );
    let ops = stream.context().load_module(compile_ptx_with_opts(
        SOURCE,
        CompileOptions {
            arch: Some("compute_80"),
            ..Default::default()
        },
    )?)?;
    let mut b = Block {
        stream,
        sage,
        ops,
        table: norm::table(stream)?,
        fx,
        lt: Session::new(stream)?,
        root,
        index: 0,
        errors: 0,
    };
    let time = b.unary(&t, false)?;
    for i in 0..count {
        b.index = i;
        x = b.run(x, &time, &global, &context)?;
    }
    stream.synchronize()?;
    ensure!(b.errors == 0, "{} bit mismatches", b.errors);
    Ok(())
}
