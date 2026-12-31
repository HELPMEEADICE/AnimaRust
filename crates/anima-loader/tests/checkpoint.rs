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
        assert_eq!(w.blocks("llm_adapter.blocks."), 6);
        let name = "blocks.0.self_attn.q_proj.weight";
        assert_eq!(w.shape(name), Some([2048, 2048].as_slice()));
        if file.contains("int8") {
            let q = w.int8(name)?.unwrap();
            assert_eq!(q.group, 256);
            assert_eq!(q.scales.len(), 2048);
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
