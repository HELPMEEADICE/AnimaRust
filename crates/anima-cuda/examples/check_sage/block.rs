//! Fixed-input DiT validation. The residual, time conditioning and text
//! context are the only inputs to the block stack. Compare on readback only.
use super::{
    Mode, Shape, bf, bytes, chain, check, config, execute,
    lt::{Dtype, Session},
    norm,
    projection::Fixture,
};
use anima_loader::Weights;
use anyhow::{Context, Result, ensure};
use cudarc::{
    driver::*,
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::{cell::RefCell, collections::HashMap, path::Path, rc::Rc, sync::Arc};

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
    weights: &'a Weights,
    cache: RefCell<HashMap<String, Rc<Buf>>>,
    validate: bool,
    first: bool,
    step_dir: Option<std::path::PathBuf>,
    inspect: Option<usize>,
    lt: Session,
    root: &'a Path,
    index: usize,
    errors: usize,
}

impl Block<'_> {
    fn embeds(&mut self, latent: &[u16], t: f32) -> Result<(Buf, Buf, Buf)> {
        ensure!(
            latent.len() == 2 * 65536 && t.is_finite(),
            "invalid batch of latents"
        );
        let mut patches = vec![0u16; 2048 * 68];
        for (i, patch) in patches.as_chunks_mut::<68>().0.iter_mut().enumerate() {
            for (j, word) in patch[..64].iter_mut().enumerate() {
                let row = 2 * (i / 32 % 32) + j / 2 % 2;
                let col = 2 * (i % 32) + j % 2;
                *word = latent[(i / 1024 * 16 + j / 4) * 4096 + row * 64 + col];
            }
        }
        let patches = self.stream.clone_htod(&patches)?;
        self.compare("x_embedder.proj.0", &patches)?;
        let x = self.linear(&patches, "x_embedder.proj.1", 68, 2048)?;
        self.compare("x_embedder", &x)?;
        let f = self.ops.load_function("time_b")?;
        let norm = self.ops.load_function("time_norm_b")?;
        let mut raw = self.stream.alloc_zeros::<f32>(4096)?;
        let mut time = self.stream.alloc_zeros::<u16>(4096)?;
        let mut normalized = self.stream.alloc_zeros::<u16>(4096)?;
        let gamma = self.weights("t_embedding_norm", &[2048])?;
        // SAFETY: the first grid fills two contiguous time vectors with
        // aligned FP32 and BF16 elements. The second grid reads each with
        // four synchronized warps. Gamma is a complete 2048-channel vector.
        // Stream ordering protects every disjoint allocation until last use.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(&t)
                .arg(&mut raw)
                .arg(&mut time)
                .launch(config(16, 1, 1, 256))?;
            self.stream
                .launch_builder(&norm)
                .arg(&time)
                .arg(gamma.as_ref())
                .arg(&mut normalized)
                .launch(config(2, 1, 1, 128))?;
        }
        if self.validate && self.index == 0 {
            self.errors += check(
                &self.root.join("diag/block"),
                "t_embedder.0",
                self.stream
                    .clone_dtoh(&raw)?
                    .into_iter()
                    .map(f32::to_le_bytes),
            )?;
        }
        self.compare("t_embedder.1.in", &time)?;
        let down = self.linear(&time, "t_embedder.1.linear_1", 2048, 2048)?;
        self.compare("t_embedder.1.linear_1", &down)?;
        let a = self.unary(&down, false)?;
        self.compare("t_embedder.1.activation", &a)?;
        let global = self.linear(&a, "t_embedder.1.linear_2", 2048, 6144)?;
        self.compare("t_embedder.1.linear_2", &global)?;
        self.compare("t_embedding_norm", &normalized)?;
        Ok((x, normalized, global))
    }

    fn final_layer(&mut self, x: &Buf, time: &Buf, global: &Buf) -> Result<Vec<u16>> {
        let down = self.linear(time, "final_layer.adaln_modulation.1", 2048, 256)?;
        let local = self.linear(&down, "final_layer.adaln_modulation.2", 256, 4096)?;
        ensure!(
            x.len() == IMAGE && local.len() == 8192 && global.len() == 12288,
            "invalid final layer"
        );
        let mut m = self.stream.alloc_zeros::<u16>(8192)?;
        let mut ln = self.stream.alloc_zeros::<u16>(IMAGE)?;
        let mut y = self.stream.alloc_zeros::<u16>(IMAGE)?;
        let add = self.ops.load_function("add_b")?;
        let ada = self.ops.load_function("ada_b")?;
        // SAFETY: the exact first grid accesses 4096 columns per batch
        // with a 6144-element stride for global. The normalization launch
        // owns 2048 rows, reads two full 2048-channel vectors per batch
        // and synchronizes its shared memory. Buffers are private, aligned
        // and kept alive by stream ordering until the final projection.
        unsafe {
            self.stream
                .launch_builder(&add)
                .arg(&local)
                .arg(global)
                .arg(&mut m)
                .arg(&4096i32)
                .launch(config(32, 1, 1, 256))?;
            self.stream
                .launch_builder(&ada)
                .arg(x)
                .arg(&m)
                .arg(&mut ln)
                .arg(&mut y)
                .arg(&4096i32)
                .launch(config(2048, 1, 1, 128))?;
        }
        let tokens = self.linear(&y, "final_layer.linear", 2048, 64)?;
        let packed = self.stream.clone_dtoh(&tokens)?;
        let mut out = vec![0u16; 2 * 65536];
        for (i, patch) in packed.as_chunks::<64>().0.iter().enumerate() {
            for (j, &word) in patch.iter().enumerate() {
                let row = 2 * (i / 32 % 32) + j / 32;
                let col = 2 * (i % 32) + j / 16 % 2;
                out[(i / 1024 * 16 + j % 16) * 4096 + row * 64 + col] = word;
            }
        }
        Ok(out)
    }
    fn weights(&self, name: &str, shape: &[usize]) -> Result<Rc<Buf>> {
        let key = if [
            "x_embedder.",
            "t_embedder.",
            "t_embedding_norm",
            "final_layer.",
        ]
        .iter()
        .any(|p| name.starts_with(*p))
        {
            format!("{name}.weight")
        } else {
            format!("blocks.{}.{name}.weight", self.index)
        };
        let w = self.weights;
        ensure!(w.shape(&key) == Some(shape), "invalid {key} shape");
        if let Some(v) = self.cache.borrow().get(&key) {
            return Ok(v.clone());
        }
        let raw = w.bf16_bytes(&key)?.context("BF16 weights required")?;
        let words: Vec<_> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| u16::from_le_bytes(*s))
            .collect();
        let buf = Rc::new(self.stream.clone_htod(&words)?);
        self.cache.borrow_mut().insert(key, buf.clone());
        Ok(buf)
    }
    fn linear(&mut self, x: &Buf, name: &str, k: usize, n: usize) -> Result<Buf> {
        let w = self.weights(name, &[n, k])?;
        self.lt
            .project(x, &w, [x.len() / k, n, k], Dtype::BF16, None)
    }
    fn compare(&mut self, key: &str, x: &Buf) -> Result<()> {
        if let Some(dir) = &self.step_dir
            && (self.inspect == Some(self.index)
                || matches!(
                    key,
                    "x_embedder" | "t_embedding_norm" | "t_embedder.1.linear_2"
                ))
        {
            write_words(dir, key, &self.stream.clone_dtoh(x)?)?;
        }
        if self.validate && self.index == 0 {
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
                Rc::new(self.stream.alloc_zeros(128)?)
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
                    .arg(gamma.as_ref())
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
        let key = format!("blocks.{}.self_attn.qkv", self.index);
        let cached = self.cache.borrow().get(&key).cloned();
        let w = if let Some(w) = cached {
            w
        } else {
            let mut all = Vec::with_capacity(3 * 2048 * 2048);
            for key in ["q", "k", "v"] {
                let name = format!("blocks.{}.self_attn.{key}_proj.weight", self.index);
                ensure!(
                    self.weights.shape(&name) == Some(&[2048, 2048]),
                    "invalid QKV shape"
                );
                let raw = self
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
            let w = Rc::new(self.stream.clone_htod(&all)?);
            self.cache.borrow_mut().insert(key, w.clone());
            w
        };
        let packed = self
            .lt
            .project(x, &w, [2048, 6144, 2048], Dtype::BF16, None)?;
        if (self.validate && self.index == 0) || self.inspect == Some(self.index) {
            let data = self.stream.clone_dtoh(&packed)?;
            for (i, key) in ["q", "k", "v"].iter().enumerate() {
                let mut values = Vec::with_capacity(IMAGE);
                for row in data.chunks_exact(6144) {
                    values.extend_from_slice(&row[i * 2048..(i + 1) * 2048]);
                }
                let name = format!("self_attn.{key}_proj");
                if let Some(dir) = &self.step_dir {
                    write_words(dir, &name, &values)?;
                }
                if self.validate {
                    self.errors += check(
                        &self.root.join("diag/block"),
                        &name,
                        values.into_iter().map(u16::to_le_bytes),
                    )?;
                }
            }
        }
        chain::inputs(
            self.sage,
            &packed,
            self.weights("self_attn.q_norm", &[128])?.as_ref(),
            self.weights("self_attn.k_norm", &[128])?.as_ref(),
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
        if self.inspect == Some(self.index) {
            for (key, buf) in ["q_hnd", "k_hnd", "v_hnd"].into_iter().zip(&qkv) {
                self.compare(&format!("{part}.{key}"), buf)?;
            }
        }
        let reference = (self.validate && self.index == 0).then_some(dir.as_path());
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
        if spatial && self.first && !self.validate && self.index == 0 {
            self.save_positive("rope", &chain::transpose(self.sage, &qkv[0], false)?)?;
        }
        self.linear(&nhd, &format!("{part}.output_proj"), 2048, 2048)
    }
    fn mlp(&mut self, x: &Buf) -> Result<Buf> {
        let up = self.linear(x, "mlp.layer1", 2048, 8192)?;
        self.compare("mlp.layer1", &up)?;
        let y = self.unary(&up, true)?;
        self.compare("mlp.activation", &y)?;
        self.linear(&y, "mlp.layer2", 8192, 2048)
    }
    fn save_positive(&self, name: &str, buf: &Buf) -> Result<()> {
        ensure!(buf.len() == IMAGE, "unexpected dump length");
        let a = self.stream.clone_dtoh(buf)?;
        save(self.root, name, &expand(&a[IMAGE / 2..]))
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
            if !self.validate && self.first && self.index == 0 && part == "self_attn" {
                self.save_positive("attn", &z)?;
            }
            x = self.gate(&x, &z, &m)?;
            self.compare(&format!("{part}.after_gate"), &x)?;
        }
        let key = format!("block{}", self.index);
        if !self.validate {
            if let Some(dir) = &self.step_dir {
                write_words(dir, &key, &self.stream.clone_dtoh(&x)?)?;
            }
            if self.first {
                self.save_positive(&key, &x)?;
            }
            return Ok(x);
        }
        let values = self.stream.clone_dtoh(&x)?;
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
    predict: bool,
) -> Result<()> {
    let fx = Fixture::new(root, Dtype::BF16)?;
    let dir = root.join("diag/block");
    let read = |name, len| -> Result<Buf> { Ok(stream.clone_htod(&bf(&dir, name, len)?)?) };
    let context = read("context", 1024 * 1024)?;

    let mut b = create(stream, sage, root, &fx.weights, true)?;
    let (mut x, t, global) = if predict {
        let latent = bf(&dir, "latent", 2 * 65536)?;
        let ts = bytes(&dir, "t", 8)?;
        ensure!(ts[..4] == ts[4..], "time mismatch between CFG branches");
        b.embeds(&latent, f32::from_le_bytes(ts[..4].try_into()?))?
    } else {
        (
            read("x_embedder", IMAGE)?,
            read("t_embedding_norm", 4096)?,
            read("global", 12288)?,
        )
    };
    let time = b.unary(&t, false)?;
    for i in 0..count {
        b.index = i;
        x = b.run(x, &time, &global, &context)?;
    }
    if predict {
        let out = b.final_layer(&x, &time, &global)?;
        b.errors += check(&dir, "dit.out", out.iter().copied().map(u16::to_le_bytes))?;
        for (branch, name) in out.chunks_exact(65536).zip(["neg_pred", "pred"]) {
            b.errors += check(
                root,
                name,
                branch.iter().map(|&v| (u32::from(v) << 16).to_le_bytes()),
            )?;
        }
    }
    stream.synchronize()?;
    ensure!(b.errors == 0, "{} bit mismatches", b.errors);
    Ok(())
}

fn create<'a>(
    stream: &'a Arc<CudaStream>,
    sage: &'a Arc<CudaModule>,
    root: &'a Path,
    weights: &'a Weights,
    validate: bool,
) -> Result<Block<'a>> {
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
    Ok(Block {
        stream,
        sage,
        ops,
        table: norm::table(stream)?,
        weights,
        cache: RefCell::default(),
        validate,
        first: true,
        step_dir: None,
        inspect: None,
        lt: Session::new(stream)?,
        root,
        index: 0,
        errors: 0,
    })
}
fn write_words(dir: &Path, key: &str, data: &[u16]) -> Result<()> {
    use std::{fs::File, io::Write};
    let bytes: Vec<_> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
    File::create_new(dir.join(format!("{key}.bin")))?.write_all(&bytes)?;
    Ok(())
}
fn save(dir: &Path, name: &str, x: &[f32]) -> Result<()> {
    use std::io::Write;
    ensure!(x.iter().all(|v| v.is_finite()), "nonfinite {name}");
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::File::create_new(dir.join(format!("{name}.bin")))?.write_all(&bytes)?;
    Ok(())
}
fn expand(x: &[u16]) -> Vec<f32> {
    x.iter()
        .map(|&a| f32::from_bits(u32::from(a) << 16))
        .collect()
}
fn pack(x: &[f32]) -> Vec<u16> {
    x.iter()
        .map(|&a| half::bf16::from_f32(a).to_bits())
        .collect()
}
fn coefficients(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    grid: &[f32],
) -> Result<Option<Vec<[f32; 3]>>> {
    ensure!(
        (2..=10001).contains(&grid.len())
            && grid
                .windows(2)
                .all(|w| w[0].is_finite() && w[0] > w[1] && w[1] > 0.),
        "invalid DPM grid"
    );
    let n = grid.len() - 1;
    let times = stream.clone_htod(grid)?;
    let mut out = stream.alloc_zeros::<f32>(n * 3)?;
    // SAFETY: each interval reads two neighboring time points and one
    // guarded previous value. Output holds 3 floats per active thread.
    // CUDA-aligned buffers on this stream survive through D2H completion.
    unsafe {
        stream
            .launch_builder(f)
            .arg(&times)
            .arg(&mut out)
            .arg(&(n as i32))
            .launch(LaunchConfig::for_num_elems(n as u32))?;
    }
    Ok(Some(stream.clone_dtoh(&out)?.as_chunks::<3>().0.to_vec()))
}

// Only the JSON request is read here. Reference files are not opened.
// All model mappings, the QKV cache and condition buffers belong to a single run.
pub fn sample(
    stream: &Arc<CudaStream>,
    sage: &Arc<CudaModule>,
    request: &Path,
    out: &Path,
) -> Result<()> {
    use anima_model::{Engine, Image, Memory, PrecisionPolicy, Stats};
    use anima_sampler::{CpuRng, Sampler, Scheduler};
    use std::{fs, time::Instant};
    let config: serde_json::Value = serde_json::from_slice(&fs::read(request)?)?;
    let a = &config["args"];
    let field = |name: &str| a[name].as_str().with_context(|| format!("missing {name}"));
    let scalar = |name: &str| {
        a[name]
            .as_f64()
            .map(|x| x as f32)
            .with_context(|| format!("missing {name}"))
    };
    let cfg = scalar("cfg")?;
    let shift = scalar("shift")?;
    let seed = a["seed"].as_u64().context("missing seed")?;
    let steps = a["steps"].as_u64().context("missing steps")? as usize;
    ensure!(
        a["width"] == 512
            && a["height"] == 512
            && a["rng"] == "cpu"
            && a["lora"] == serde_json::json!([])
            && a["profile"] == "default"
            && a["serial"] == false
            && (1..=10000).contains(&steps)
            && cfg.is_finite()
            && cfg != 1.0
            && shift.is_finite()
            && shift > 0.0,
        "expected 512-square default batched CFG, CPU RNG and no adapters"
    );
    let sampler: Sampler = field("sampler")?.parse().map_err(anyhow::Error::msg)?;
    let scheduler: Scheduler = field("scheduler")?.parse().map_err(anyhow::Error::msg)?;
    let model = Path::new(field("model")?);
    let te = Path::new(field("text_encoder")?);
    let decoder = Path::new(field("vae")?);
    let prompt = field("prompt")?;
    let negative = field("negative")?;
    fs::create_dir(out)?;
    let trace = out.join("trace");
    let gpu = anima_cuda::Cuda::new(0)?;
    let mut engine = Engine::open_with_precision(
        gpu,
        model,
        Some(te),
        Some(decoder),
        Memory::Normal,
        PrecisionPolicy {
            source_text_weights: true,
            ..Default::default()
        },
    )?;
    let weights = Weights::open(model)?;
    let depth = weights.blocks("blocks.");
    ensure!(matches!(depth, 28 | 40), "unsupported DiT depth");
    let mut b = create(stream, sage, &trace, &weights, false)?;
    let f = b.ops.load_function("dpm_coefficients")?;
    let start = Instant::now();
    let [positive, negative] = engine.encode_prompts(prompt, negative, Some(&trace))?;
    ensure!(
        positive.len() == 512 * 1024 && negative.len() == 512 * 1024,
        "expected padded 512-key conditioning"
    );
    let context = stream.clone_htod(&pack(&[negative, positive].concat()))?;
    let text = start.elapsed();
    let mut rng = CpuRng::new(seed);
    let noise = rng.sample(65536);
    save(&trace, "noise", &noise)?;
    let start = Instant::now();
    let diagnostic = std::env::var_os("ANIMA_SAGE_TRACE").is_some_and(|v| v == "1");
    let inspect = std::env::var("ANIMA_SAGE_INSPECT")
        .ok()
        .map(|v| -> Result<_> {
            let (s, b) = v.split_once(':').context("expected step:block")?;
            let pair = (s.parse::<usize>()?, b.parse::<usize>()?);
            ensure!(
                diagnostic && (1..=steps).contains(&pair.0) && pair.1 < depth,
                "invalid step:block"
            );
            Ok(pair)
        })
        .transpose()?;
    let mut first = true;
    let z = anima_sampler::sample_predictions(
        sampler,
        scheduler,
        steps,
        shift,
        noise,
        &mut |n| rng.sample(n),
        &mut |idx, x, t| {
            let step = idx + 1;
            b.step_dir = None;
            b.inspect = None;
            if diagnostic && inspect.is_none_or(|v| v.0 == step) {
                let dir = trace.join("diag/dit").join(format!("step{step}"));
                fs::create_dir_all(&dir)?;
                write_words(&dir, "latent", &pack(x).repeat(2))?;
                save(&dir, "t", &[t, t])?;
                b.step_dir = Some(dir);
                b.inspect = inspect.filter(|v| v.0 == step).map(|v| v.1);
            }
            b.first = first;
            b.index = 0;
            let (mut state, tn, global) = b.embeds(&pack(x).repeat(2), t)?;
            let time = b.unary(&tn, false)?;
            for i in 0..depth {
                b.index = i;
                state = b.run(state, &time, &global, &context)?;
            }
            let output = b.final_layer(&state, &time, &global)?;
            if let Some(dir) = &b.step_dir {
                write_words(dir, "pred", &output)?;
            }
            let preds = expand(&output);
            let (n, p) = preds.split_at(65536);
            if first {
                save(&trace, "pred", p)?;
                save(&trace, "neg_pred", n)?;
                first = false;
            }
            Ok(p.iter()
                .zip(n)
                .zip(x)
                .map(|((&p, &n), &x)| {
                    let (p, n) = (x - t * p, x - t * n);
                    n + cfg * (p - n)
                })
                .collect())
        },
        &mut |step, x| {
            println!("step {step}/{steps}");
            save(&trace, &format!("step{step}"), x)
        },
        |grid| coefficients(stream, &f, grid),
        true,
    )?;
    stream.synchronize()?;
    let denoise = start.elapsed();
    let weight_bytes: usize = b.cache.borrow().values().map(|w| w.len() * 2).sum();
    drop(b);
    let start = Instant::now();
    let y = super::vae::decode(stream, &Weights::open(decoder)?, &z)?;
    let rgb = engine.quantize_rgb(&y);
    let decode = start.elapsed();
    save(&trace, "vae", &y)?;
    save(
        &trace,
        "rgb",
        &rgb.iter().map(|&v| v as f32).collect::<Vec<_>>(),
    )?;
    let (live, peak) = engine.memory();
    let image = Image {
        width: 512,
        height: 512,
        rgb,
        stats: Stats {
            cfg_batch: 2,
            text,
            denoise,
            decode,
            live,
            peak,
        },
    };
    let info = serde_json::json!({
        "request":a,"gpu":stream.context().name()?,"engine":"SM89 validation example",
        "dit":"BF16 cuBLASLt + INT8 QK / E4M3 PV SageAttention2","text":"source -> FP32",
        "vae":"BF16 convolution and SDPA, FP32 accumulation","weight_bytes":weight_bytes,
        "cfg_batch":2,"cfg_order":["negative","positive"],"sampler_precision":"FP32",
        "seconds_including_traces":{"text":text.as_secs_f64(),"denoise":denoise.as_secs_f64(),"decode":decode.as_secs_f64()}
    });
    image.save(&out.join("result.png"), &info.to_string())?;
    fs::write(out.join("run.json"), serde_json::to_vec_pretty(&info)?)?;
    println!("{info}");
    Ok(())
}
pub fn decode_reference(stream: &Arc<CudaStream>, root: &Path, out: &Path) -> Result<()> {
    use anima_model::{Image, Stats};
    use std::{
        fs,
        time::{Duration, Instant},
    };
    let config: serde_json::Value = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    let a = &config["args"];
    ensure!(
        a["profile"] == "default" && a["width"] == 512 && a["height"] == 512,
        "requires a 512-square default capture"
    );
    let steps = a["steps"].as_u64().context("missing steps")?;
    let model = Weights::open(Path::new(a["vae"].as_str().context("missing VAE")?))?;
    let raw = bytes(root, &format!("step{steps}"), 65536 * 4)?;
    let z: Vec<_> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    fs::create_dir(out)?;
    let start = Instant::now();
    let y = super::vae::decode(stream, &model, &z)?;
    let decode = start.elapsed();
    let rgb: Vec<_> = y
        .iter()
        .map(|v| ((v.clamp(-1., 1.) + 1.) * 127.5) as u8)
        .collect();
    save(out, "vae", &y)?;
    save(
        out,
        "rgb",
        &rgb.iter().map(|&v| v as f32).collect::<Vec<_>>(),
    )?;
    let image = Image {
        width: 512,
        height: 512,
        rgb,
        stats: Stats {
            cfg_batch: 0,
            text: Duration::ZERO,
            denoise: Duration::ZERO,
            decode,
            live: 0,
            peak: 0,
        },
    };
    image.save(
        &out.join("result.png"),
        "SM89 BF16 fixed-latent VAE validation",
    )?;
    println!("fixed input step{steps}, BF16 decode including JIT/weights: {decode:?}");
    Ok(())
}
