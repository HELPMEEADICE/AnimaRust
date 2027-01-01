use super::*;

/// A validated pair of row-major matrices. Apply to the original input as
/// `scale * ((X @ down.T) @ up.T)`, independently of any base quantization.
pub struct Layer {
    pub name: String,
    pub rank: usize,
    pub input: usize,
    pub output: usize,
    pub down: Vec<f16>,
    pub up: Vec<f16>,
    pub scale: f32,
    /// Source-precision factors (down, up), only requested for offline
    /// mixed merges when either matrix cannot be represented as FP16.
    pub merge_source: Option<(Vec<f32>, Vec<f32>)>,
}

#[derive(Default)]
pub struct Lora {
    pub layers: Vec<Layer>,
    pub unmatched: Vec<String>,
    pub errors: Vec<String>,
}

pub type PromptWithTags = (String, Vec<(String, f32)>);

/// Strip only Forge LoRA tags. Resolve paths separately, restricting searches
/// to the caller's approved model directory.
pub fn parse_tags(mut prompt: &str) -> Result<PromptWithTags> {
    let mut out = String::with_capacity(prompt.len());
    let mut adapters = Vec::new();
    while let Some((before, rest)) = prompt.split_once("<lora:") {
        out.push_str(before);
        let (fields, after) = rest.split_once('>').context("unterminated LoRA tag")?;
        let (name, strength) = match fields.rsplit_once(':') {
            Some((n, v)) => (n, v.trim().parse::<f32>().context("invalid LoRA weight")?),
            None => (fields, 1.),
        };
        ensure!(
            !name.trim().is_empty() && strength.is_finite(),
            "invalid LoRA tag: {fields}"
        );
        adapters.push((name.trim().to_owned(), strength));
        prompt = after;
    }
    out.push_str(prompt);
    Ok((out, adapters))
}

// Target index -> original layer index, as in Forge's Anima BLOCK_MAPPINGS.
const EXPAND_28: [usize; 40] = [
    0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 16, 17, 18,
    18, 19, 20, 20, 21, 22, 22, 23, 24, 24, 25, 26, 27,
];

fn key(module: &str) -> String {
    let mut name = module;
    for prefix in [
        "base_model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "net.",
        "transformer.",
        "text_encoders.qwen3_06b.",
        "lora_unet_",
        "lora_te1_",
        "lora_te_",
        "lora_transformer_",
    ] {
        if let Some(rest) = name.strip_prefix(prefix) {
            name = rest;
        }
    }
    let flat = name.replace('.', "_");
    if flat.starts_with("layers_") {
        format!("model_{flat}")
    } else {
        flat
    }
}

#[derive(Default)]
struct Pair<'a> {
    down: Option<&'a str>,
    up: Option<&'a str>,
    alpha: Option<&'a str>,
    unsupported: bool,
}

fn pairs(checkpoint: &Weights) -> Result<BTreeMap<&str, Pair<'_>>> {
    let mut result = BTreeMap::<&str, Pair>::new();
    for name in checkpoint.names() {
        for (suffix, part) in [
            (".lora_down.weight", 0),
            (".lora_up.weight", 1),
            (".lora_A.weight", 0),
            (".lora_B.weight", 1),
            (".lora_A.default.weight", 0),
            (".lora_B.default.weight", 1),
            (".lora.down.weight", 0),
            (".lora.up.weight", 1),
            (".alpha", 2),
            (".dora_scale", 3),
            (".lokr_w1", 3),
            (".lora_mid.weight", 3),
        ] {
            if let Some(stem) = name.strip_suffix(suffix) {
                let p = result.entry(stem).or_default();
                let target = match part {
                    0 => &mut p.down,
                    1 => &mut p.up,
                    2 => &mut p.alpha,
                    _ => {
                        p.unsupported = true;
                        break;
                    }
                };
                ensure!(
                    target.replace(name).is_none(),
                    "duplicate LoRA component: {stem}"
                );
                break;
            }
        }
    }
    ensure!(!result.is_empty(), "no supported LoRA keys");
    Ok(result)
}

fn resolve(
    w: &Weights,
    pair: &Pair,
    name: &str,
    shape: &[usize],
    strength: f32,
    preserve: bool,
) -> Result<Layer> {
    ensure!(
        !pair.unsupported,
        "LoKr, DoRA or LoCon middle matrix requires a different adapter operation"
    );
    let down = pair.down.context("missing down projection")?;
    let up = pair.up.context("missing up projection")?;
    let [output, input] = *shape else {
        bail!("base is not a matrix: {shape:?}")
    };
    let down_shape = w.tensor(down)?.shape.as_slice();
    let up_shape = w.tensor(up)?.shape.as_slice();
    let rank = *down_shape.first().context("scalar LoRA matrix")?;
    ensure!(
        rank > 0 && down_shape == [rank, input] && up_shape == [output, rank],
        "shape mismatch: base={shape:?}, down={down_shape:?}, up={up_shape:?}"
    );
    let alpha = if let Some(key) = pair.alpha {
        ensure!(
            w.tensor(key)?.shape.iter().product::<usize>() == 1,
            "expected scalar alpha"
        );
        w.f32(key)?[0]
    } else {
        rank as f32
    };
    let scale = strength * (alpha / rank as f32);
    ensure!(scale.is_finite(), "non-finite LoRA scale");
    let merge_source =
        if preserve && (w.tensor(down)?.dtype != Dtype::F16 || w.tensor(up)?.dtype != Dtype::F16) {
            let (a, b) = (w.f32(down)?, w.f32(up)?);
            ensure!(
                a.iter().chain(&b).all(|x| x.is_finite()),
                "non-finite LoRA source"
            );
            Some((a, b))
        } else {
            None
        };
    let down = w.f16(down)?;
    let up = w.f16(up)?;
    ensure!(
        down.iter().chain(&up).all(|x| x.is_finite()),
        "LoRA contains non-finite FP16 values"
    );
    Ok(Layer {
        name: name.to_owned(),
        input,
        output,
        rank,
        down,
        up,
        scale,
        merge_source,
    })
}

/// Match against actual model keys rather than reversing underscore separators
/// (which would corrupt names like self_attn and output_proj).
pub fn load_lora(
    path: &Path,
    base: &Weights,
    text: Option<&Weights>,
    strength: f32,
) -> Result<Lora> {
    load_lora_impl(path, base, text, strength, false)
}

/// As in load_lora, but retain non-FP16 source factors until the offline
/// FP32 delta has been computed, including BF16 values below half range.
pub fn load_lora_for_merge(
    path: &Path,
    base: &Weights,
    text: Option<&Weights>,
    strength: f32,
) -> Result<Lora> {
    load_lora_impl(path, base, text, strength, true)
}

fn load_lora_impl(
    path: &Path,
    base: &Weights,
    text: Option<&Weights>,
    strength: f32,
    preserve: bool,
) -> Result<Lora> {
    ensure!(strength.is_finite(), "non-finite LoRA strength");
    let checkpoint = Weights::open(path)?;
    let modules = pairs(&checkpoint)?;
    let src = modules
        .keys()
        .filter_map(|m| {
            key(m)
                .strip_prefix("blocks_")?
                .split_once('_')?
                .0
                .parse::<usize>()
                .ok()
        })
        .max()
        .map_or(0, |v| v.saturating_add(1));
    let dst = base.blocks("blocks.");
    ensure!(
        src <= dst,
        "LoRA requires at least {src} blocks but base has {dst}"
    );
    let expand = (1..=28).contains(&src) && dst == 40;
    let mut index = BTreeMap::<String, Vec<(&str, &[usize])>>::new();
    for (name, t) in base
        .tensors
        .iter()
        .chain(text.into_iter().flat_map(|te| te.tensors.iter()))
    {
        let Some(module) = name.strip_suffix(".weight") else {
            continue;
        };
        let mut alias = key(module);
        if expand
            && let Some(rest) = alias.strip_prefix("blocks_")
            && let Some((i, tail)) = rest.split_once('_')
        {
            let n = EXPAND_28
                .get(i.parse::<usize>()?)
                .context("invalid Anima block")?;
            alias = format!("blocks_{n}_{tail}");
        }
        let targets = index.entry(alias).or_default();
        if !targets.iter().any(|(n, _)| *n == name) {
            targets.push((name, &t.shape));
        }
    }
    let mut result = Lora::default();
    for (module, pair) in modules {
        let Some(targets) = index.get(&key(module)) else {
            result.unmatched.push(module.to_owned());
            continue;
        };
        for &(name, shape) in targets {
            match resolve(&checkpoint, &pair, name, shape, strength, preserve) {
                Ok(layer) => result.layers.push(layer),
                Err(e) => result.errors.push(format!("{module} -> {name}: {e}")),
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_tags() -> Result<()> {
        assert_eq!(
            parse_tags("cat <lora:tail:-0.5><lora:ink:1.2>night")?,
            (
                "cat night".into(),
                vec![("tail".into(), -0.5), ("ink".into(), 1.2)]
            )
        );
        for s in ["<lora::0.5>", "<lora:a:NaN>", "<lora:b:2"] {
            assert!(parse_tags(s).is_err());
        }
        Ok(())
    }

    #[test]
    fn alias_mapping() {
        assert_eq!(
            key("lora_unet_blocks_0_self_attn_q_proj"),
            key("diffusion_model.blocks.0.self_attn.q_proj")
        );
        assert_eq!(
            key("lora_te_layers_10_mlp_gate_proj"),
            key("model.layers.10.mlp.gate_proj")
        );
        assert_eq!(
            key("lora_te_llm_adapter_blocks_5_self_attn_v_proj"),
            key("llm_adapter.blocks.5.self_attn.v_proj")
        );
    }
}
