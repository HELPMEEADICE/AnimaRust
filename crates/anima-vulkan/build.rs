//! Build shaders for embedding in the executable. glslang is a host build
//! dependency only. No Vulkan SDK, CUDA compiler or runtime shader files.
use glslang::{
    Compiler, CompilerOptions, ShaderInput, ShaderSource, ShaderStage, SpirvVersion, Target,
    VulkanVersion,
};
use std::{env, fs, path::PathBuf};

fn main() {
    let source_dir = PathBuf::from("../../kernels/vulkan");
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let compiler = Compiler::acquire().expect("initializing glslang");
    let options = CompilerOptions {
        target: Target::Vulkan {
            version: VulkanVersion::Vulkan1_1,
            spirv_version: SpirvVersion::SPIRV1_3,
        },
        ..Default::default()
    };
    let weights_path = source_dir.join("weights.glsl");
    println!("cargo:rerun-if-changed={}", weights_path.display());
    let weights = fs::read_to_string(weights_path).unwrap();
    let math_path = source_dir.join("math.glsl");
    println!("cargo:rerun-if-changed={}", math_path.display());
    let math = fs::read_to_string(math_path).unwrap();
    let round_path = source_dir.join("round.glsl");
    println!("cargo:rerun-if-changed={}", round_path.display());
    let round = fs::read_to_string(round_path).unwrap();
    let gelu_path = source_dir.join("gelu.glsl");
    println!("cargo:rerun-if-changed={}", gelu_path.display());
    let gelu = fs::read_to_string(gelu_path).unwrap();
    for name in [
        "point",
        "packed_point",
        "packed_gemm",
        "packed_cooperative",
        "packed_cooperative128",
        "packed_vae96",
        "kv_pack",
        "stream128",
        "stream64",
        "mixed128",
        "mixed64",
        "text_rope",
        "dpm",
        "norm",
        "norm_vector",
        "rms_rope",
        "text_gemm",
        "text_gemv",
        "gemm",
        "gemv",
        "cooperative",
        "cooperative128",
        "mod2",
        "gelu128",
        "round128",
        "patch68",
        "attention",
        "causal_short",
        "causal_long",
        "sdpa64",
        "sdpa128",
        "sdpa_text128",
        "sdpa_text64",
        "attention_tile",
        "attn64",
        "attn128",
        "attn384",
        "convrot",
    ] {
        let dim = name
            .strip_prefix("attn")
            .or_else(|| name.strip_prefix("stream"))
            .or_else(|| name.strip_prefix("mixed"))
            .or_else(|| name.strip_prefix("sdpa_text"))
            .or_else(|| name.strip_prefix("sdpa"));
        let path = source_dir.join(if name.starts_with("mixed") {
            "mixed.comp".to_owned()
        } else if name.starts_with("stream") {
            "stream.comp".to_owned()
        } else if name == "packed_vae96" {
            "cooperative.comp".to_owned()
        } else if matches!(name, "gelu128" | "round128") {
            "cooperative128.comp".to_owned()
        } else if let Some(original) = name.strip_prefix("packed_") {
            format!("{original}.comp")
        } else if name == "patch68" {
            "cooperative.comp".to_owned()
        } else if name.starts_with("sdpa") {
            "sdpa.comp".to_owned()
        } else if dim.is_some() {
            "attention_subgroup.comp".to_owned()
        } else {
            format!("{name}.comp")
        });
        println!("cargo:rerun-if-changed={}", path.display());
        let source = ShaderSource::from(
            fs::read_to_string(&path)
                .unwrap()
                .replace(
                    "PACKED_VARIANT",
                    if name.starts_with("packed_") {
                        "1"
                    } else {
                        "0"
                    },
                )
                .replace("HEAD_DIM", dim.unwrap_or(""))
                .replace(
                    "TEXT_GQA_VARIANT",
                    if name == "sdpa_text128" { "1" } else { "0" },
                )
                .replace(
                    "TEXT_ADAPTER_VARIANT",
                    if name == "sdpa_text64" { "1" } else { "0" },
                )
                .replace("VAE_96", if name == "packed_vae96" { "1" } else { "0" })
                .replace("PATCH_INPUT", if name == "patch68" { "1" } else { "0" })
                .replace("GELU_VARIANT", if name == "gelu128" { "1" } else { "0" })
                .replace("ROUND_VARIANT", if name == "round128" { "1" } else { "0" })
                .replace(r#"#include "gelu.glsl""#, &gelu)
                .replace(r#"#include "math.glsl""#, &math)
                .replace(r#"#include "round.glsl""#, &round)
                .replace(r#"#include "weights.glsl""#, &weights),
        );
        let input = ShaderInput::new(&source, ShaderStage::Compute, &options, None, None).unwrap();
        let words = compiler
            .create_shader(input)
            .and_then(|shader| shader.compile())
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let bytes = words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        fs::write(output.join(format!("{name}.spv")), bytes).unwrap();
    }
}
