use std::{io::Write, path::PathBuf};

use anima_loader::Weights;
use anyhow::Result;
use tempfile::NamedTempFile;

#[test]
#[ignore = "requires ANIMA_GGUF pointing to Abiray/anima-base-v1.0-Q4_K_S.gguf"]
fn gguf_model() -> Result<()> {
    let w = Weights::open(&PathBuf::from(std::env::var("ANIMA_GGUF")?))?;
    println!("{}", w.inspect());
    assert_eq!(w.names().count(), 685);
    assert_eq!(w.blocks("blocks."), 28);
    // Independent full-tensor sums from gguf-py 0.19.0 at float64.
    for (key, expected) in [
        (
            "blocks.0.adaln_modulation_cross_attn.1.weight",
            -341.8543573021889,
        ),
        (
            "blocks.0.adaln_modulation_mlp.2.weight",
            -33.710179686546326,
        ),
        ("blocks.0.cross_attn.k_norm.weight", 6.3471291065216064),
        ("final_layer.adaln_modulation.1.weight", 191.9580843448639),
    ] {
        let vals = w.f32(key)?;
        let sum: f64 = vals.iter().map(|&v| v as f64).sum();
        assert!(
            (expected - sum).abs() < 1e-6,
            "{key}: reference {expected}, got {sum}"
        );
        if let Some(&cols) = w.shape(key).and_then(|s| s.get(1)) {
            assert_eq!(w.rows(key, &[1])?, vals[cols..2 * cols]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ANIMA_MODELS and ANIMA_LORA for a 28-block adapter"]
fn native_lora() -> Result<()> {
    let root = PathBuf::from(std::env::var("ANIMA_MODELS")?);
    let adapter = PathBuf::from(std::env::var("ANIMA_LORA")?);
    let text = Weights::open(&root.join("text_encoder/qwen_3_06b_base.safetensors"))?;
    let ids = [151935, 0, 151935];
    let emb = text.rows("model.embed_tokens.weight", &ids)?;
    assert_eq!(emb.len(), 3 * 1024);
    assert_eq!(&emb[..1024], &emb[2048..]);
    assert!(text.rows("model.embed_tokens.weight", &[151936]).is_err());
    for file in [
        "anima-base-v1.0.safetensors",
        "Anima-2.9B-preview-v1.safetensors",
        "Anima-2.9B-preview-v1_int8_convrot.safetensors",
    ] {
        let w = Weights::open(&root.join("Stable-diffusion").join(file))?;
        let l = anima_loader::load_lora(&adapter, &w, Some(&text), -1.25)?;
        assert!(l.errors.is_empty(), "{:?}", l.errors.first());
        assert!(l.unmatched.is_empty(), "{:?}", l.unmatched.first());
        let dit = l
            .layers
            .iter()
            .filter(|p| p.name.starts_with("blocks."))
            .count();
        println!("{file}: {dit} DiT + {} other modules", l.layers.len() - dit);
        assert!(dit >= 10 * w.blocks("blocks."));
        assert!(l.layers.iter().all(|p| p.scale < 0.));
    }
    Ok(())
}

fn fixture(bytes: &[u8]) -> Result<NamedTempFile> {
    let mut file = NamedTempFile::new()?;
    file.write_all(bytes)?;
    Ok(file)
}

#[test]
fn malformed_data_is_rejected() -> Result<()> {
    for broken in [&b""[..], &[255; 8], &[0; 16], b"this is not a tensor"] {
        let f = fixture(broken)?;
        assert!(Weights::open(f.path()).is_err());
    }
    Ok(())
}

fn int8_file(descriptor: &str, scales: &[&str]) -> Result<NamedTempFile> {
    let mut payload = vec![0u8; 512];
    payload[0] = 1;
    payload[256] = 255;
    let mut header = serde_json::json!({
        "net.a.weight":{"dtype":"I8","shape":[2,256],"data_offsets":[0,512]}
    });
    if !descriptor.is_empty() {
        payload.extend(descriptor.as_bytes());
        header["net.a.comfy_quant"] = serde_json::json!({
            "dtype":"U8","shape":[descriptor.len()],"data_offsets":[512,payload.len()]
        });
    }
    for key in scales {
        let start = payload.len();
        payload.extend(2f32.to_le_bytes());
        payload.extend(3f32.to_le_bytes());
        header[format!("net.a.{key}")] = serde_json::json!({
            "dtype":"F32","shape":[2,1],"data_offsets":[start,payload.len()]
        });
    }
    let header = header.to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(payload);
    fixture(&bytes)
}

#[test]
fn int8_convrot_defaults_and_nested_parameters() -> Result<()> {
    for (desc, group) in [
        ("", 0),
        (r#"{"format":"int8_tensorwise"}"#, 0),
        (r#"{"format":"int8_tensorwise","convrot":true}"#, 256),
        (
            r#"{"format":"int8_tensorwise","params":{"convrot":true,"convrot_groupsize":16}}"#,
            16,
        ),
        (
            r#"{"format":"int8_tensorwise","convrot":false,"params":{"convrot":true}}"#,
            0,
        ),
    ] {
        for scale in ["weight_scale", "scale_weight"] {
            let file = int8_file(desc, &[scale])?;
            let w = Weights::open(file.path())?;
            let packed = w.int8("a.weight")?.unwrap();
            assert_eq!(packed.group, group);
            assert_eq!(packed.scales, [2., 3.]);
            let decoded = w.f32("a.weight")?;
            let factor = (group.max(1) as f32).sqrt();
            assert_eq!(decoded[0], 2. / factor);
            assert_eq!(decoded[256], -3. / factor);
        }
    }
    Ok(())
}

#[test]
fn reject_invalid_int8_metadata() -> Result<()> {
    for desc in [
        r#"{"format":"int8_tensorwise","convrot":"true"}"#,
        r#"{"format":"int8_tensorwise","params":{"convrot":null}}"#,
        r#"{"format":"int8_tensorwise","params":[]}"#,
        r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":"128"}"#,
        r#"{"format":"int8_tensorwise","convrot":true,"params":{"convrot_groupsize":-1}}"#,
        r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128}"#,
        r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":1024}"#,
    ] {
        let file = int8_file(desc, &["weight_scale"])?;
        let w = Weights::open(file.path())?;
        assert!(w.int8("a.weight").is_err(), "{desc}");
        assert!(w.f32("a.weight").is_err(), "{desc}");
    }
    let file = int8_file("", &["weight_scale", "scale_weight"])?;
    let w = Weights::open(file.path())?;
    assert!(w.int8("a.weight").is_err());
    assert!(w.f32("a.weight").is_err());
    Ok(())
}

#[test]
fn integrated_checkpoint_and_scaled_fp8() -> Result<()> {
    let header = serde_json::json!({
        "model.diffusion_model.net.blocks.0.self_attn.k_proj.weight":
            {"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[0,4]},
        "model.diffusion_model.net.blocks.0.self_attn.k_proj.weight_scale":
            {"dtype":"F32","shape":[2,1],"data_offsets":[4,12]},
        "first_stage_model.decoder.conv1.bias":
            {"dtype":"BF16","shape":[1],"data_offsets":[12,14]},
        "text_encoders.qwen3_06b.transformer.model.norm.weight":
            {"dtype":"F8_E5M2","shape":[1],"data_offsets":[14,15]},
        "text_encoders.llm.model.layers.0.self_attn.q_norm.weight":
            {"dtype":"BF16","shape":[1],"data_offsets":[15,17]}
    })
    .to_string();
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend(header.as_bytes());
    data.extend([0x38, 0xb8, 0x40, 0x30]);
    data.extend(2f32.to_le_bytes());
    data.extend(3f32.to_le_bytes());
    data.extend([0x80, 0x3f, 0x3c, 0x00, 0x40]);
    let f = fixture(&data)?;
    let w = Weights::open(f.path())?;
    let packed = w.packed_fp8("blocks.0.self_attn.k_proj.weight")?.unwrap();
    assert_eq!(packed.data, [0x38, 0xb8, 0x40, 0x30]);
    assert_eq!(packed.scales, [2., 3.]);
    assert!(!packed.e5m2);
    assert!(w.packed_fp8("model.norm.weight")?.is_none());
    assert!(w.packed_fp8("decoder.conv1.bias")?.is_none());
    assert_eq!(
        w.f32("blocks.0.self_attn.k_proj.weight")?,
        [2., -2., 6., 1.5]
    );
    assert_eq!(w.f32("decoder.conv1.bias")?, [1.]);
    assert_eq!(w.f32("model.norm.weight")?, [1.]);
    assert_eq!(w.f32("model.layers.0.self_attn.q_norm.weight")?, [2.]);
    assert!(w.f32("unknown").is_err());
    Ok(())
}

fn fp8_file(dtype: &str, descriptor: &str, scale: Option<f32>) -> Result<NamedTempFile> {
    let mut payload = vec![0x3c, 0xbc, 0x40, 0x38];
    let mut header = serde_json::json!({
        "net.a.weight":{"dtype":dtype, "shape":[2,2],"data_offsets":[0,4]}
    });
    if !descriptor.is_empty() {
        payload.extend(descriptor.as_bytes());
        header["net.a.comfy_quant"] = serde_json::json!({
            "dtype":"U8", "shape":[descriptor.len()], "data_offsets":[4,payload.len()]
        });
    }
    if let Some(v) = scale {
        let start = payload.len();
        payload.extend(v.to_le_bytes());
        header["net.a.weight_scale"] = serde_json::json!({
            "dtype":"F32","shape":[],"data_offsets":[start,payload.len()]
        });
    }
    let header = header.to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(payload);
    fixture(&bytes)
}

#[test]
fn weight_clone_pins_mapping_and_catalog() -> Result<()> {
    let file = fp8_file("F8_E4M3", "", None)?;
    let weights = Weights::open(file.path())?;
    let shared = weights.clone();
    let key = "a.weight";
    assert!(std::ptr::eq(weights.raw(key)?, shared.raw(key)?));
    assert!(std::ptr::eq(
        weights.shape(key).unwrap(),
        shared.shape(key).unwrap()
    ));
    drop(weights);
    assert_eq!(shared.shape(key), Some(&[2, 2][..]));
    assert_eq!(shared.raw(key)?, [0x3c, 0xbc, 0x40, 0x38]);
    Ok(())
}

#[test]
fn packed_fp8_scalar_and_unit_scales() -> Result<()> {
    for (ty, fmt, e5m2) in [
        ("F8_E4M3", "float8_e4m3fn", false),
        ("F8_E5M2", "float8_e5m2", true),
    ] {
        let desc = serde_json::json!({"format":fmt,"full_precision_matrix_mult":true}).to_string();
        for (descriptor, scale) in [("", None), (desc.as_str(), Some(2.))] {
            let file = fp8_file(ty, descriptor, scale)?;
            let w = Weights::open(file.path())?;
            let packed = w.packed_fp8("a.weight")?.unwrap();
            assert_eq!(packed.e5m2, e5m2);
            let multiplier = scale.unwrap_or(1.);
            assert_eq!(packed.scales, [multiplier, multiplier]);
            assert_eq!(packed.data.as_ptr(), w.raw("a.weight")?.as_ptr());
            let plain = if e5m2 {
                [1., -1., 2., 0.5]
            } else {
                [1.5, -1.5, 2., 1.]
            };
            assert_eq!(w.f32("a.weight")?, plain.map(|x| x * multiplier));
        }
    }
    Ok(())
}

#[test]
fn reject_inconsistent_fp8_metadata() -> Result<()> {
    for desc in [
        r#"{"format":"float8_e5m2"}"#,
        r#"{"format":"mxfp8"}"#,
        r#"{"format":"float8_e4m3fn","convrot":true}"#,
        r#"{"format":"float8_e4m3fn","params":{"group_size":32}}"#,
        "{}",
        "not JSON",
    ] {
        let file = fp8_file("F8_E4M3", desc, None)?;
        let w = Weights::open(file.path())?;
        assert!(w.packed_fp8("a.weight").is_err());
        assert!(w.f32("a.weight").is_err());
    }
    let file = fp8_file("F8_E4M3", "", Some(f32::NAN))?;
    let w = Weights::open(file.path())?;
    assert!(w.packed_fp8("a.weight").is_err());
    Ok(())
}

#[test]
#[ignore = "requires ANIMA_FP8 pointing to the scaled E4M3 Anima v1.0 file"]
fn fp8_model() -> Result<()> {
    let w = Weights::open(&PathBuf::from(std::env::var("ANIMA_FP8")?))?;
    let mut count = 0;
    for name in w.names() {
        if let Some(matrix) = w.packed_fp8(name)? {
            let shape = w.shape(name).unwrap();
            assert!(!matrix.e5m2);
            assert_eq!(matrix.data.len(), shape[0] * shape[1]);
            assert_eq!(matrix.scales.len(), shape[0]);
            assert!(
                matrix
                    .scales
                    .iter()
                    .all(|s| *s == matrix.scales[0] && *s > 0.)
            );
            count += 1;
        }
    }
    assert_eq!(count, 250);
    Ok(())
}

#[test]
#[ignore = "requires ANIMA_MODELS pointing to Forge's models directory"]
fn native_models() -> Result<()> {
    let root = PathBuf::from(std::env::var("ANIMA_MODELS")?);
    for (file, depth) in [
        ("anima-base-v1.0.safetensors", 28),
        ("Anima-2.9B-preview-v1.safetensors", 40),
        ("Anima-2.9B-preview-v1_int8_convrot.safetensors", 40),
        ("silvermoonmixAnimaEvolved_v2329B_bf16.safetensors", 40),
    ] {
        let w = Weights::open(&root.join("Stable-diffusion").join(file))?;
        println!("{}", w.inspect());
        assert_eq!(w.blocks("blocks."), depth);
        assert_eq!(w.convrot256_dit(), file.contains("int8"));
        assert_eq!(w.blocks("llm_adapter.blocks."), 6);
        let name = "blocks.0.self_attn.q_proj.weight";
        assert_eq!(w.shape(name), Some([2048, 2048].as_slice()));
        if file.contains("int8") {
            let mut counts = [0; 40];
            for key in w.names() {
                if let Some(q) = w.int8(key)? {
                    let suffix = key.strip_prefix("blocks.").unwrap();
                    let (block, _) = suffix.split_once('.').unwrap();
                    counts[block.parse::<usize>()?] += 1;
                    let shape = w.shape(key).unwrap();
                    assert_eq!(q.group, 256, "{key}");
                    assert_eq!(q.scales.len(), shape[0], "{key}");
                    assert_eq!(q.data.len(), shape[0] * shape[1], "{key}");
                }
            }
            assert_eq!(counts, [16; 40]);
            assert!(w.int8(name)?.is_some());
            let plain =
                Weights::open(&root.join("Stable-diffusion/Anima-2.9B-preview-v1.safetensors"))?;
            let reference = plain.f32(name)?;
            let actual = w.f32(name)?;
            let (mut aa, mut ab, mut bb) = (0f64, 0f64, 0f64);
            for (&a, &b) in actual.iter().zip(&reference) {
                aa += (a * a) as f64;
                ab += (a * b) as f64;
                bb += (b * b) as f64;
            }
            let cosine = ab / (aa * bb).sqrt();
            println!("decoded INT8 vs BF16 {name} cosine={cosine}");
            assert!(cosine > 0.995);
        }
    }
    Ok(())
}
