# AnimaRust 开发接续记录

## 采样器与 GPU 接续检查点

- 提交 0fba718 和 4ced58f 完成 CUDA 补偿注意力、Vulkan 精确计算路径和两端 DPM++ 2M 标量修正。埋入 PTX 的 Windows 包由构建机 NVRTC 编译，运行时需要驱动与 cuBLAS。CLI 可显式选用 `--vulkan-precise`。
- RTX 4080 SUPER 上两个初始失败案例都已按原始限制通过。CUDA 的 8 个扩展测试中所有 latent 逐步一致，见 docs/solver-matrix/cuda.csv。Vulkan 384×256 原样例通过，正在复验其余 6 组。工具为 tools/solver_matrix.py，历史参考 artifacts/solver-*/ref 与 artifacts/round2/more，未注入噪声。
- 测量在 artifacts/round2/finalperf，CUDA 已完成三种采样器的独占计时。Forge 报告在 docs/benchmark/forge*.json。正在做量化和 LoRA 回归、Vulkan 性能与最终包复验。仍需保留硬件未测项。

## 第二轮检查点

- 接续时 HEAD 为 3952a39。原始阈值不动。e1b8493 和 59f7db8 修正 CPU 噪声、网格和更新次序。固定真实速度场后 Euler A 每步一致，DPM++ 2M 的 CUDA 末步相对 RMSE 约 2.44e-7。见 docs/solver-replay.md。
- CUDA 与 Vulkan 短提示 Qwen 对齐实验完成，Euler A 原失败样例通过，DPM++ 2M 自由运行仍超限。正在核查适配器与 DiT 的高精度 SDPA。实验在 artifacts/round2，参考条件不可替代原生计算。
- Forge 实机基准见 docs/forge-benchmark.md。接下来重跑双后端同参数、扩展种子和原始验收集、检查打包。稳定发布仍须满足 ROADMAP.md。

## 上轮检查点

- 本记录更新前的 Git HEAD 是 `644ea65`。引擎代码基线 `f05503a`，压缩 FP8 与 LoRA 验收 `81622e8`，社区微调 `aef2196`，文档 `c8ab207`，Windows 打包脚本 `969dcb2`。记录本身提交后的 HEAD 见 `git log -1`。工作目录 K:/oss/AnimaRust。版本为 0.1.0-dev，尚未创建稳定标签。
- 本机 Windows x86_64 GNU Rust 1.97，RTX 4080 SUPER 32760 MiB，CUDA 12.6，驱动 621.14，Intel UHD 770。Forge 位于 G:/sd-webui-forge-neo-aki-v1/sd-webui-forge-classic，保持只读。仅开发对照可用 G:/sd-webui-forge-neo-aki-v1/python/python.exe -B。正式运行不需要 Python。不要提交图片、权重与转储。
- 七个 Rust crate 共享完整网络。标准 28 层、2.9B 40 层、ConvRot INT8、缩放 FP8 E4M3FN、GGUF、原生双路 LoRA、Qwen3、T5 适配器、Wan 解码、四种采样器与 GPU 后端均已出图。精度及限制以 docs/compatibility.md 为准。

## 验收与复现

- `cargo fmt --all -- --check`、全特性 Clippy（-D warnings）、常规测试 25 项、release 实卡和权重测试 13 项通过。用 tools/test-hardware.ps1 重跑实卡组。早期传相对路径时 Cargo 在子 crate 目录找不到权重，已改为提前解析绝对路径并复验通过。Windows 双后端、CUDA-only、Vulkan-only 构建均通过。Linux x86_64 和 aarch64 均通过 cargo check，未在 Linux 真机执行。
- artifacts/reference{,29,8}{,_lora} 保存六份 Python 参考和 manifest，运行 tools/matrix.ps1 可重建双端报告。512² Euler 12 步的 12 组 756 个节点通过，详见 docs/final。artifacts/Alpine-Express.png 为独立生成噪声的 CUDA 1024²、28 步、CFG 4.5、seed 114514 验收图。对照 PSNR 40.938 dB，SSIM 0.994389。
- 最终双后端 exe 的 SHA256 为 `B144E5816F3CD3851F9F0B13D83EF529DBD2F06B002B6398DA4D6FB5C49A46D7`。artifacts/regression 包含原 12 组、标准 FP8 开关 LoRA 4 组、独立 GGUF 2 组、三合一 GGUF 加 LoRA 2 组、silvermoonmix 2.9B 2 组和 1024² CUDA 1 组。共 23 组 Euler、1393 个节点全部通过。运行 `python -B tools/check_reports.py artifacts/regression` 实测两套指标实现最大差 1.596445e-12。图像误差见 docs/compatibility.md。另两种采样器失败见下文。
- CUDA、Vulkan 分别连续生成 100 张不同像素的 256²、4 步 PNG，结束时跟踪分配稳定在 4818.31 与 5330.19 MiB。真实多 LoRA 热切换、零权重、反复卸载、流式加载及基准见 docs/benchmark.md。时间与内存的定义见文档，尚无完整 WebUI 对照。
- 单后端程序在精简 PATH 下复测的 PNG 与之前的双端运行结果逐字节相同。解压版分别通过 AIO Turbo Q4_K 单文件加 jinchi_style_anima_v1 强度 0.35 的灯塔出图，文件位于 artifacts/AIO-{CUDA,Vulkan}-LoRA.png。tools/package.ps1 可以构建含依赖清单的三种 Windows 包。

## 已定位问题与后续

- 已修复 NVRTC norm 符号冲突、暂存槽复用期间的 CUDA 事件同步错误。可选 Vulkan 协作矩阵在非整块时曾触发驱动崩溃，现限制为完整 FP16 分块，默认仍为通用内核。
- Euler A / Simple 与 DPM++ 2M / Normal 在 384×256、8 步轨迹未达到阈值。共享输入逐步重放和独立 VAE 对照见 docs/samplers.md。下一步分离注意力归约、各层小误差与采样历史放大，保持原始报告和阈值。
- 补更多 GGUF 量化组合和带缩放的 E5M2 真实整模、更多种子、文本 LoRA、Turing 22 GB、AMD 及 Linux 实机、完整 Forge/ComfyUI 公平对比。fenrir 样本实际是 LoKr + DoRA，已拒绝按普通 LoRA 执行。3.8B 也需独立连接器。继续按 ROADMAP.md 跟进。
