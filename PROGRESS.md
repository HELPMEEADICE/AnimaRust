# AnimaRust 工作记录

- 已有 CUDA 和 Vulkan 原生端到端推理，含 Qwen3、T5 适配器、28/40 层 Cosmos、Wan VAE、四采样器、mmap、ConvRot INT8、GGUF、LoRA。基础检查点 ad7de94，当前 HEAD 以 git log -1 为准。
- 本机 Windows GNU Rust 1.97，RTX 4080 SUPER 32760 MiB，CUDA 12.6 驱动 621.14，Intel UHD 770。Forge 位于 G:/sd-webui-forge-neo-aki-v1/sd-webui-forge-classic，只读。通过 G:/sd-webui-forge-neo-aki-v1/python/python.exe -B 运行对照。
- artifacts/reference{,29,8}{,_lora} 中有对照和 manifest.json。真实 CUDA 标准 512² Euler 12 步的 artifacts/cuda.png 对 reference PSNR 35.91 / SSIM 0.9772。Vulkan artifacts/vk/result.png 为 39.78 / 0.9915。详见 docs/validation 与 tools/compare.py。artifacts/gg.png 是 Q4_K_S 真图。
- artifacts/stability.jsonl 中连续 100 张 CUDA 256²、4 步，100 个不同 PNG，跟踪的常驻分配保持 4818.31 MiB。该负载和并发验证用于稳定性，不作性能对比。
- fenrir 风格文件实际为 LoKr 加 DoRA，标准 LoRA 路径会拒绝。双 LoRA 测试应使用两个有 up/down 对的文件。初次 NVRTC 符号 norm 冲突已修复。
- 下一步核实双后端所有矩阵、热切换、低显存和性能。运行 cargo fmt、cargo clippy、cargo test 和 release 构建。严禁将 Python 用于正式推理，不改 Forge，不提交图像与权重。
