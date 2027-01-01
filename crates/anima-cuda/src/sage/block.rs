//! SM89 BF16 transformer. Validation compares device outputs only on explicit fixed-input runs.
use super::{
    Mode, Shape, bf, bytes, chain, check, config, execute,
    lt::{Dtype, Session},
    norm,
    profile::Capture,
    projection::Fixture,
};
use anima_loader::Weights;
use anyhow::{Context, Result, ensure};
use cudarc::driver::*;
use std::{cell::RefCell, collections::HashMap, path::Path, rc::Rc, sync::Arc};

type Buf = CudaSlice<u16>;
const IMAGE: usize = 2048 * 2048;
struct Block {
    stream: Arc<CudaStream>,
    capture: Capture,
    sage: Arc<CudaModule>,
    ops: Arc<CudaModule>,
    table: CudaSlice<f32>,
    weights: Weights,
    merged: anima_tensor::MergedDit,
    cache: RefCell<HashMap<String, Rc<Buf>>>,
    cross_kv: Box<[Option<super::PackedKv>]>,
    validate: bool,
    first: bool,
    step_dir: Option<std::path::PathBuf>,
    inspect: Option<usize>,
    lt: Session,
    root: std::path::PathBuf,
    index: usize,
    errors: usize,
}

impl Block {
    // The ordinary and concatenated QKV projections must observe the same
    // overlay. Validate the byte count before handing any slice to the GPU.
    fn append_weight(&self, key: &str, dst: &mut Vec<u16>) -> Result<()> {
        let raw = self
            .weights
            .bf16_bytes(key)?
            .context("BF16 weights required")?;
        if let Some(data) = self.merged.get(key) {
            ensure!(
                data.len().checked_mul(2) == Some(raw.len()),
                "invalid merged {key} length"
            );
            dst.extend(
                data.iter()
                    .map(|a| half::bf16::from_f32(a.to_f32()).to_bits()),
            );
        } else {
            dst.extend(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| u16::from_le_bytes(*s)),
            );
        }
        Ok(())
    }

    fn embeds(&mut self, latent: &[u16], t: f32) -> Result<(Buf, Buf, Buf)> {
        ensure!(
            latent.len() == 2 * 65536 && t.is_finite(),
            "invalid batch of latents"
        );
        self.capture.stage("sage.patch");
        let mut patches = vec![0u16; 2048 * 68];
        for (i, patch) in patches.as_chunks_mut::<68>().0.iter_mut().enumerate() {
            for (j, word) in patch[..64].iter_mut().enumerate() {
                let row = 2 * (i / 32 % 32) + j / 2 % 2;
                let col = 2 * (i % 32) + j % 2;
                *word = latent[(i / 1024 * 16 + j / 4) * 4096 + row * 64 + col];
            }
        }
        let patches = self.capture.upload(&self.stream, "sage.latent", &patches)?;
        self.compare("x_embedder.proj.0", &patches)?;
        let x = self.linear(&patches, "x_embedder.proj.1", 68, 2048)?;
        self.compare("x_embedder", &x)?;
        self.capture.stage("sage.time");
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
            let event = self.capture.begin(&self.stream, "sage.time_embedding")?;
            self.stream
                .launch_builder(&f)
                .arg(&t)
                .arg(&mut raw)
                .arg(&mut time)
                .launch(config(16, 1, 1, 256))?;
            drop(event);
            let _event = self.capture.begin(&self.stream, "sage.time_norm")?;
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
        let a = self.unary(down, false)?;
        self.compare("t_embedder.1.activation", &a)?;
        let global = self.linear(&a, "t_embedder.1.linear_2", 2048, 6144)?;
        self.compare("t_embedder.1.linear_2", &global)?;
        self.compare("t_embedding_norm", &normalized)?;
        Ok((x, normalized, global))
    }

    fn final_layer(&mut self, x: &Buf, time: &Buf, global: &Buf) -> Result<Vec<u16>> {
        self.capture.stage("sage.final");
        let down = self.linear(time, "final_layer.adaln_modulation.1", 2048, 256)?;
        let mut m = self.linear(&down, "final_layer.adaln_modulation.2", 256, 4096)?;
        ensure!(
            x.len() == IMAGE && m.len() == 8192 && global.len() == 12288,
            "invalid final layer"
        );
        // SAFETY: ada_b overwrites every aligned element of the exact
        // 2048x2048 output before use. On error the stream drops it unread.
        let mut y = unsafe { self.stream.alloc::<u16>(IMAGE)? };
        let add = self.ops.load_function("add_b")?;
        let ada = self.ops.load_function("ada_b")?;
        // SAFETY: the exact first grid accesses 4096 columns per batch
        // with a 6144-element stride for global. Only m[i] changes in place.
        // The null u64 norm pointer disables its store. The normalization launch
        // owns 2048 rows, reads two full 2048-channel vectors per batch
        // and synchronizes its shared memory. Buffers are private, aligned
        // and kept alive by stream ordering until the final projection.
        unsafe {
            let event = self.capture.begin(&self.stream, "sage.modulation_add")?;
            self.stream
                .launch_builder(&add)
                .arg(&mut m)
                .arg(global)
                .arg(&4096i32)
                .launch(config(32, 1, 1, 256))?;
            drop(event);
            let _event = self.capture.begin(&self.stream, "sage.adaln")?;
            self.stream
                .launch_builder(&ada)
                .arg(x)
                .arg(&m)
                .arg(&0u64) // no diagnostic norm output
                .arg(&mut y)
                .arg(&4096i32)
                .launch(config(2048, 1, 1, 128))?;
        }
        let tokens = self.linear(&y, "final_layer.linear", 2048, 64)?;
        let packed = self
            .capture
            .download(&self.stream, "sage.prediction", &tokens)?;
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
        let w = &self.weights;
        ensure!(w.shape(&key) == Some(shape), "invalid {key} shape");
        if let Some(v) = self.cache.borrow().get(&key) {
            return Ok(v.clone());
        }
        let mut words = Vec::new();
        self.append_weight(&key, &mut words)?;
        let buf = Rc::new(self.capture.upload(&self.stream, "sage.weight", &words)?);
        self.cache.borrow_mut().insert(key, buf.clone());
        Ok(buf)
    }
    fn linear(&mut self, x: &Buf, name: &str, k: usize, n: usize) -> Result<Buf> {
        let w = self.weights(name, &[n, k])?;
        let _event = if self.capture.0.is_some() {
            let projection = match name {
                "mlp.layer1" => "cublaslt.sage.mlp1",
                "mlp.layer2" => "cublaslt.sage.mlp2",
                "cross_attn.q_proj" => "cublaslt.sage.q",
                "cross_attn.k_proj" => "cublaslt.sage.k",
                "cross_attn.v_proj" => "cublaslt.sage.v",
                "cross_attn.output_proj" | "self_attn.output_proj" => "cublaslt.sage.output",
                _ => "cublaslt.sage.projection",
            };
            self.capture.begin(&self.stream, projection)?
        } else {
            None
        };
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
            write_words(
                dir,
                key,
                &self.capture.download(&self.stream, "sage.trace", x)?,
            )?;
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
    fn unary(&self, mut x: Buf, gelu: bool) -> Result<Buf> {
        ensure!(
            x.len() == if gelu { IMAGE * 4 } else { 4096 },
            "invalid activation"
        );
        let f = self.ops.load_function("unary_b")?;
        let grid = config(x.len() / 256, 1, 1, 256);
        let _event = self
            .capture
            .begin(&self.stream, if gelu { "sage.gelu" } else { "sage.silu" })?;
        // SAFETY: 256 divides both lengths. One thread per unique
        // BF16 element. Private aligned buffers share the engine stream,
        // which orders each launch before use or release of its results.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(&mut x)
                .arg(&i32::from(gelu))
                .launch(grid)?;
        }
        Ok(x)
    }
    fn modulation(&mut self, time: &Buf, global: &Buf, part: &str) -> Result<Buf> {
        let key = format!("adaln_modulation_{part}");
        let down = self.linear(time, &format!("{key}.1"), 2048, 256)?;
        let mut local = self.linear(&down, &format!("{key}.2"), 256, 6144)?;
        self.compare(&format!("{part}.modulation.0"), time)?;
        self.compare(&format!("{part}.modulation.1"), &down)?;
        self.compare(&format!("{part}.modulation.2"), &local)?;
        ensure!(
            local.len() == 12288 && global.len() == 12288,
            "invalid modulation"
        );
        let f = self.ops.load_function("add_b")?;
        // SAFETY: equal lengths, exact grid. Each lane updates one local BF16 value.
        // Stream guards keep the disjoint aligned allocations live through launch.
        unsafe {
            let _event = self.capture.begin(&self.stream, "sage.modulation_add")?;
            self.stream
                .launch_builder(&f)
                .arg(&mut local)
                .arg(global)
                .arg(&6144i32)
                .launch(config(48, 1, 1, 256))?;
        }
        self.compare(&format!("{part}.modulation"), &local)?;
        Ok(local)
    }
    fn ada(&mut self, x: &Buf, m: &Buf, part: &str) -> Result<Buf> {
        ensure!(
            x.len() == IMAGE && m.len() == 12288,
            "invalid modulation operands"
        );
        let f = self.ops.load_function("ada_b")?;
        let record = (self.validate && self.index == 0)
            || (self.step_dir.is_some() && self.inspect == Some(self.index));
        // SAFETY: ada_b initializes every element of both requested matrices
        // on the same stream. Only the diagnostic store is nullable. No
        // earlier reads are possible and errors release unused allocations.
        let (mut n, mut y) = unsafe {
            let norm = if record {
                Some(self.stream.alloc::<u16>(IMAGE)?)
            } else {
                None
            };
            (norm, self.stream.alloc::<u16>(IMAGE)?)
        };
        // SAFETY: one block per 2048-column row, four warps and 1024 rows
        // per conditioning vector. Aligned nonaliasing buffers live through
        // ordered launches. The CUDA barriers protect shared partial sums.
        unsafe {
            let _event = self.capture.begin(&self.stream, "sage.adaln")?;
            let mut args = self.stream.launch_builder(&f);
            args.arg(x).arg(m);
            if let Some(norm) = &mut n {
                args.arg(norm);
            } else {
                args.arg(&0u64);
            }
            args.arg(&mut y)
                .arg(&6144i32)
                .launch(config(2048, 1, 1, 128))?;
        }
        if let Some(norm) = &n {
            self.compare(&format!("{part}.norm"), norm)?;
        }
        self.compare(&format!("{part}.ada"), &y)?;
        Ok(y)
    }
    fn gate(&self, x: &mut Buf, z: &Buf, m: &Buf) -> Result<()> {
        ensure!(
            x.len() == IMAGE && z.len() == IMAGE && m.len() == 12288,
            "invalid gate operands"
        );
        let f = self.ops.load_function("gate_b")?;
        let _event = self.capture.begin(&self.stream, "sage.gate_residual")?;
        // SAFETY: each thread reads then replaces its own BF16 x[i]. Gate indices
        // are in the last 2048 columns of each modulation. Disjoint buffers
        // belong to one stream, which orders accesses before reclamation.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(x)
                .arg(z)
                .arg(m)
                .launch(config(IMAGE / 256, 1, 1, 256))?;
        }
        Ok(())
    }
    fn cross_project(&mut self, input: &Buf, key: &str) -> Result<Buf> {
        let (k, length) = if key == "q" {
            (2048, 1024)
        } else {
            (1024, 512)
        };
        let norm = key != "v";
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
        let _event = self.capture.begin(
            &self.stream,
            if norm {
                "sage.cross_rms_hnd"
            } else {
                "sage.v_hnd"
            },
        )?;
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
                self.append_weight(&name, &mut all)?;
            }
            let w = Rc::new(self.capture.upload(&self.stream, "sage.weight", &all)?);
            self.cache.borrow_mut().insert(key, w.clone());
            w
        };
        let packed = {
            let _event = self.capture.begin(&self.stream, "cublaslt.sage.qkv")?;
            self.lt
                .project(x, &w, [2048, 6144, 2048], Dtype::BF16, None)?
        };
        if (self.validate && self.index == 0) || self.inspect == Some(self.index) {
            let data = self.capture.download(&self.stream, "sage.trace", &packed)?;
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
            &self.sage,
            &packed,
            self.weights("self_attn.q_norm", &[128])?.as_ref(),
            self.weights("self_attn.k_norm", &[128])?.as_ref(),
            &self.table,
            &self.capture,
        )
    }
    fn attention(&mut self, x: &Buf, context: &Buf, part: &str) -> Result<Buf> {
        let spatial = part == "self_attn";
        self.capture.stage(if spatial {
            "sage.self.projection"
        } else {
            "sage.cross.projection"
        });
        let keep = !self.validate && !spatial && self.inspect != Some(self.index);
        let qkv = if spatial {
            self.spatial(x)?
        } else {
            let q = self.cross_project(x, "q")?;
            if keep && let Some(kv) = &self.cross_kv[self.index] {
                self.capture.stage("sage.cross.attention");
                let hnd = kv.attention(&self.sage, &q, &self.capture)?;
                return self.output_projection(hnd, part);
            }
            [
                q,
                self.cross_project(context, "k")?,
                self.cross_project(context, "v")?,
            ]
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
        self.capture.stage(if spatial {
            "sage.self.attention"
        } else {
            "sage.cross.attention"
        });
        let (hnd, errors) = execute(
            &self.sage,
            reference,
            shape,
            Mode::Check,
            qkv.each_ref(),
            &self.capture,
            keep.then(|| &mut self.cross_kv[self.index]),
        )?;
        self.errors += errors;
        if spatial && self.first && !self.validate && self.index == 0 {
            self.capture.stage("sage.trace");
            self.save_positive(
                "rope",
                &chain::transpose(&self.sage, &qkv[0], false, &self.capture)?,
            )?;
        }
        self.output_projection(hnd, part)
    }
    fn output_projection(&mut self, hnd: Buf, part: &str) -> Result<Buf> {
        let spatial = part == "self_attn";
        self.capture.stage(if spatial {
            "sage.self.attention"
        } else {
            "sage.cross.attention"
        });
        let nhd = chain::transpose(&self.sage, &hnd, false, &self.capture)?;
        self.compare(&format!("{part}.output_proj.in"), &nhd)?;
        self.capture.stage(if spatial {
            "sage.self.output"
        } else {
            "sage.cross.output"
        });
        self.linear(&nhd, &format!("{part}.output_proj"), 2048, 2048)
    }
    fn mlp(&mut self, x: &Buf) -> Result<Buf> {
        let up = self.linear(x, "mlp.layer1", 2048, 8192)?;
        self.compare("mlp.layer1", &up)?;
        let y = self.unary(up, true)?;
        self.compare("mlp.activation", &y)?;
        self.linear(&y, "mlp.layer2", 8192, 2048)
    }
    fn save_positive(&self, name: &str, buf: &Buf) -> Result<()> {
        ensure!(buf.len() == IMAGE, "unexpected dump length");
        let a = self.capture.download(&self.stream, "sage.trace", buf)?;
        save(&self.root, name, &expand(&a[IMAGE / 2..]))
    }
    fn run(&mut self, mut x: Buf, time: &Buf, global: &Buf, context: &Buf) -> Result<Buf> {
        for part in ["self_attn", "cross_attn", "mlp"] {
            self.capture.stage("sage.modulation");
            let m = self.modulation(time, global, part)?;
            self.capture.stage("sage.adaln");
            let a = self.ada(&x, &m, part)?;
            let z = if part == "mlp" {
                self.capture.stage("sage.mlp");
                self.mlp(&a)?
            } else {
                self.attention(&a, context, part)?
            };
            self.compare(&format!("{part}.out"), &z)?;
            if !self.validate && self.first && self.index == 0 && part == "self_attn" {
                self.save_positive("attn", &z)?;
            }
            self.capture.stage("sage.gate");
            self.gate(&mut x, &z, &m)?;
            self.compare(&format!("{part}.after_gate"), &x)?;
        }
        let key = format!("block{}", self.index);
        if !self.validate {
            if let Some(dir) = &self.step_dir {
                write_words(
                    dir,
                    &key,
                    &self.capture.download(&self.stream, "sage.trace", &x)?,
                )?;
            }
            if self.first {
                self.save_positive(&key, &x)?;
            }
            return Ok(x);
        }
        let values = self.stream.clone_dtoh(&x)?;
        let data = bytes(&self.root, &key, IMAGE * 2)?;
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
    first_only: bool,
    predict: bool,
) -> Result<()> {
    let fx = Fixture::new(root, Dtype::BF16)?;
    let dir = root.join("diag/block");
    let read = |name, len| -> Result<Buf> { Ok(stream.clone_htod(&bf(&dir, name, len)?)?) };
    let context = read("context", 1024 * 1024)?;

    let mut b = create(stream, sage, root, fx.weights, true, Capture::default())?;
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
    let time = b.unary(t, false)?;
    let count = if first_only { 1 } else { b.cross_kv.len() };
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

fn create(
    stream: &Arc<CudaStream>,
    sage: &Arc<CudaModule>,
    root: &Path,
    weights: Weights,
    validate: bool,
    capture: Capture,
) -> Result<Block> {
    let ops = stream.context().load_module(super::aux_ptx(false)?)?;
    let depth = weights
        .dense_bf16_dit_blocks()
        .context("Sage requires 28 or 40 complete dense BF16 Anima blocks")?;
    Ok(Block {
        stream: stream.clone(),
        capture,
        sage: sage.clone(),
        ops,
        table: norm::table(stream)?,
        weights,
        merged: Default::default(),
        cache: RefCell::default(),
        cross_kv: std::iter::repeat_with(|| None).take(depth).collect(),
        validate,
        first: true,
        step_dir: None,
        inspect: None,
        lt: Session::new(stream)?,
        root: root.to_owned(),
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

// This pipeline is bound to immutable model files and one engine stream.
// All BF16 caches are destroyed with that engine. The condition is always
// replaced at prepare time, including when the previous request failed.
struct Pipeline {
    block: Block,
    decoder: super::vae::Decoder,
    condition: Option<Buf>,
    step: usize,
    inspect: Option<(usize, usize)>,
    diagnostic: bool,
}

pub(super) fn open(
    stream: &Arc<CudaStream>,
    weights: &Weights,
    decoder: &Weights,
    capture: Capture,
) -> Result<Box<dyn anima_tensor::SagePipeline>> {
    ensure!(
        stream.context().compute_capability()? == (8, 9),
        "Sage requires SM89"
    );
    ensure!(!weights.is_quantized(), "Sage requires unquantized Anima");
    let sage = stream
        .context()
        .load_module(cudarc::nvrtc::Ptx::from_src(super::generated_ptx()))?;
    let block = create(
        stream,
        &sage,
        Path::new(""),
        weights.clone(),
        false,
        capture.clone(),
    )?;
    let ops = stream.context().load_module(super::aux_ptx(true)?)?;
    let decoder = super::vae::Decoder::new(stream, decoder.clone(), ops, capture, &block.lt)?;
    let diagnostic = std::env::var_os("ANIMA_SAGE_TRACE").is_some_and(|v| v == "1");
    let inspect = std::env::var("ANIMA_SAGE_INSPECT")
        .ok()
        .map(|v| -> Result<_> {
            let (s, b) = v.split_once(':').context("expected step:block")?;
            let pair = (s.parse::<usize>()?, b.parse::<usize>()?);
            ensure!(
                diagnostic && pair.0 > 0 && pair.1 < block.cross_kv.len(),
                "invalid step:block"
            );
            Ok(pair)
        })
        .transpose()?;
    Ok(Box::new(Pipeline {
        block,
        decoder,
        condition: None,
        step: 0,
        inspect,
        diagnostic,
    }))
}

impl anima_tensor::SagePipeline for Pipeline {
    fn replace_merged(&mut self, weights: anima_tensor::MergedDit) {
        self.block.cache.get_mut().clear();
        self.block.cross_kv.fill_with(|| None);
        self.condition = None;
        self.step = 0;
        self.block.merged = weights;
    }
    fn prepare(&mut self, positive: &[f32], negative: &[f32]) -> Result<()> {
        self.block.capture.stage("sage.condition");
        self.block.cross_kv.fill_with(|| None);
        self.condition = None;
        self.step = 0;
        ensure!(
            positive.len() == 512 * 1024
                && negative.len() == 512 * 1024
                && positive.iter().chain(negative).all(|v| v.is_finite()),
            "expected two complete 512-row conditions"
        );
        let mut words = pack(negative);
        words.extend(pack(positive));
        self.condition = Some(self.block.capture.upload(
            &self.block.stream,
            "sage.condition",
            &words,
        )?);
        Ok(())
    }
    fn predict(&mut self, latent: &[f32], t: f32, trace: Option<&Path>) -> Result<[Vec<f32>; 2]> {
        ensure!(
            latent.len() == 65536 && latent.iter().all(|x| x.is_finite()),
            "invalid 512-square latent"
        );
        let b = &mut self.block;
        let context = self
            .condition
            .as_ref()
            .context("missing Sage conditioning")?;
        b.first = trace.is_some() && self.step == 0;
        self.step += 1;
        let step = self.step;
        b.step_dir = None;
        b.inspect = None;
        b.index = 0;
        let batch = pack(latent).repeat(2);
        if let Some(trace) = trace {
            b.root = trace.to_owned();
            if self.diagnostic && self.inspect.is_none_or(|v| v.0 == step) {
                let dir = trace.join("diag/dit").join(format!("step{step}"));
                std::fs::create_dir_all(&dir)?;
                write_words(&dir, "latent", &batch)?;
                save(&dir, "t", &[t, t])?;
                b.step_dir = Some(dir);
                b.inspect = self.inspect.filter(|v| v.0 == step).map(|v| v.1);
            }
        }
        let (mut state, tn, global) = b.embeds(&batch, t)?;
        let time = b.unary(tn, false)?;
        for i in 0..b.cross_kv.len() {
            b.index = i;
            state = b.run(state, &time, &global, context)?;
        }
        let output = b.final_layer(&state, &time, &global)?;
        if let Some(dir) = &b.step_dir {
            write_words(dir, "pred", &output)?;
        }
        let (n, p) = output.split_at(65536);
        Ok([expand(p), expand(n)])
    }
    fn decode(&mut self, z: &[f32]) -> Result<Vec<f32>> {
        self.decoder.decode(z)
    }
    fn resident_bytes(&self) -> u64 {
        let b = &self.block;
        let weights: usize = b.cache.borrow().values().map(|w| w.len() * 2).sum();
        let context = self.condition.as_ref().map_or(0, |x| x.len() * 2);
        let kv: usize = b
            .cross_kv
            .iter()
            .flatten()
            .map(super::PackedKv::bytes)
            .sum();
        (weights + context + kv + super::lt::LIMIT + b.table.len() * 4) as u64
            + self.decoder.resident_bytes()
    }
}
