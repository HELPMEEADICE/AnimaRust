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
    for name in [
        "point",
        "text_rope",
        "norm",
        "norm_vector",
        "rms_rope",
        "gemm",
        "cooperative",
        "attention",
        "causal_short",
        "sdpa64",
        "attention_tile",
        "attn64",
        "attn128",
        "attn384",
        "convrot",
    ] {
        let dim = name.strip_prefix("attn");
        let path = source_dir.join(if dim.is_some() {
            "attention_subgroup.comp".to_owned()
        } else {
            format!("{name}.comp")
        });
        println!("cargo:rerun-if-changed={}", path.display());
        let source = ShaderSource::from(
            fs::read_to_string(&path)
                .unwrap()
                .replace("HEAD_DIM", dim.unwrap_or(""))
                .replace(r#"#include "math.glsl""#, &math)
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
