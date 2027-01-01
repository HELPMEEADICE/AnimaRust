//! Replay fixed Q/K/V on Vulkan. This does not test cumulative inference.
//! cargo run -p anima-vulkan --release --example check_text_attention -- trace/diag
//! Append a layer stem such as model.layers.3.self_attn to check only that layer.
use anima_tensor::{Backend, Op};
use anima_vulkan::Vulkan;
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeSet, env, fs, path::Path};

const USAGE: &str = "check_text_attention <diag> [all|qwen|adapter|layer_stem] [device]";

// Look for any of the four files so an incomplete layer cannot silently
// disappear when the missing file happens to be the query.
fn layers(dir: &Path, filter: &str) -> Result<Vec<String>> {
    let mut names = BTreeSet::new();
    for entry in fs::read_dir(dir).with_context(|| dir.display().to_string())? {
        let name = entry?.file_name();
        let Some((stem, field)) = name
            .to_str()
            .and_then(|s| s.strip_suffix(".bin")?.rsplit_once('.'))
        else {
            continue;
        };
        if !matches!(field, "rope" | "key" | "value" | "sdpa") {
            continue;
        }
        let (adapter, suffix) = if let Some(s) = stem.strip_prefix("model.layers.") {
            (false, s)
        } else if let Some(s) = stem.strip_prefix("llm_adapter.blocks.") {
            (true, s)
        } else {
            continue;
        };
        let Some((index, kind)) = suffix.split_once('.') else {
            continue;
        };
        let cross = kind == "cross_attn";
        if !(kind == "self_attn" || adapter && cross) {
            continue;
        }
        if filter == "all" || filter == stem || filter == if adapter { "adapter" } else { "qwen" } {
            names.insert((adapter, index.parse::<usize>()?, cross, stem.to_owned()));
        }
    }
    ensure!(
        !names.is_empty(),
        "no text layers for {filter} in {}",
        dir.display()
    );
    Ok(names.into_iter().map(|(_, _, _, stem)| stem).collect())
}

fn load(path: &Path, width: usize) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    ensure!(
        !bytes.is_empty()
            && bytes.len().is_multiple_of(width * 4)
            && bytes.len() / 4 <= i32::MAX as usize,
        "{} has {} bytes, expected complete FP32 rows of width {width}",
        path.display(),
        bytes.len()
    );
    let values: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite input in {}",
        path.display()
    );
    Ok(values)
}

fn check(gpu: &Vulkan, dir: &Path, name: &str) -> Result<usize> {
    let causal = name.starts_with("model.");
    let heads = 16;
    let (kv, dim) = if causal { (8, 128) } else { (16, 64) };
    let read = |field, width| load(&dir.join(format!("{name}.{field}.bin")), width);
    let query = read("rope", heads * dim)?;
    let key = read("key", kv * dim)?;
    let value = read("value", kv * dim)?;
    let expected = read("sdpa", heads * dim)?;
    let q = query.len() / (heads * dim);
    let k = key.len() / (kv * dim);
    ensure!(key.len() == value.len(), "K/V lengths differ");
    ensure!(query.len() == expected.len(), "Q/output lengths differ");
    ensure!(
        q == k || name.ends_with(".cross_attn"),
        "self attention has q={q}, k={k}"
    );
    let op = Op::TextAttention {
        q,
        k,
        heads,
        kv,
        dim,
        causal,
    };
    let output = gpu.run(
        op,
        &[
            &gpu.upload(&query)?,
            &gpu.upload(&key)?,
            &gpu.upload(&value)?,
        ],
        expected.len(),
    )?;
    let actual = gpu.read(&output, expected.len())?;
    ensure!(actual.len() == expected.len(), "incomplete GPU readback");
    let mut mismatches = 0;
    let mut max_abs = 0f64;
    for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        if got.to_bits() == want.to_bits() {
            continue;
        }
        mismatches += 1;
        max_abs = if got.is_finite() {
            max_abs.max((f64::from(got) - f64::from(want)).abs())
        } else {
            f64::INFINITY
        };
        if mismatches <= 5 {
            println!(
                "{name} row={} head={} channel={} got={got:?} ({:#010x}) expected={want:?} ({:#010x})",
                i / (heads * dim),
                i / dim % heads,
                i % dim,
                got.to_bits(),
                want.to_bits()
            );
        }
    }
    println!(
        "{name} q={q} k={k} mismatches={mismatches}/{} max_abs={max_abs:e}",
        expected.len()
    );
    Ok(mismatches)
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let path = args.next().context(USAGE)?;
    let dir = Path::new(&path);
    let filter = args.next().unwrap_or_else(|| "all".into());
    let device = args
        .next()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    ensure!(args.next().is_none(), USAGE);
    let names = layers(dir, &filter)?;
    let gpu = Vulkan::with_precision(device, false)?;
    println!(
        "{} | {} | {} layers",
        gpu.device_name(),
        gpu.capabilities().dense_text,
        names.len()
    );
    let mut total = 0;
    for name in &names {
        total += check(&gpu, dir, name).with_context(|| name.clone())?;
    }
    println!("checked={} mismatches={total}", names.len());
    ensure!(total == 0, "{total} FP32 bit mismatches");
    Ok(())
}
