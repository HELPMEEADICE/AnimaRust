# AnimaRust

主线可用 `cargo build --release -p anima-cli --features experimental-sage-memory` 试用 [A100](docs/cuda-a100.md)。该开关包含 [A97](docs/sage-text-memory.md) 的优化，并在稠密 Sage 去噪后释放本图 KV 和条件缓冲，优化 Wan 解码。默认构建不启用。

[A88 Windows 开发包](docs/release-a88.md)含显式 W8A8。通过十组解压实卡检查、65 条完整回归轨迹和 3 条显式 W8A8 独立轨迹。

开发验证可用 [BF16 固定解码配对工具](docs/benchmark.md)比较两版 CUDA 解码器。显存与速度实验分列[换词及缓存命中](docs/sage-text-memory.md)和 [Wan 解码](docs/vae-tiles.md)，默认推理策略保持不变。

[A87 独立开发包](docs/release-a87.md)已通过解压和设备检查。实测 1024²、12 步 DPM++ 2M 的热请求中位耗时为 Forge 3.292 秒、CUDA 3.166 秒，原生整卡采样峰值更高。[同机对照](docs/sage-stores.md)列出计时与显存范围。

源码支持显式 [SM89 ConvRot256 W8A8](docs/convrot-block.md)，仅限 2.9B INT8、512²、合批 CFG、无 LoRA，需指定 `--precision auto --attention sage-int8 --memory high`。三组整网共 225 个节点逐字节一致。默认 INT8 仍走 W8A16。A87 开发包不含此实验。

SM89 的 [SageAttention 减写优化](docs/sage-stores.md)已通过 23 条独立自由采样轨迹。1024² 的两轮原生热测分别缩短 0.93% 和 2.63%，冷启动收益不稳定。

本项目原创代码采用 [GNU Affero 通用公共许可证第 3 版](LICENSE)（AGPL-3.0-only）。第三方组件沿用[各自的许可](THIRD_PARTY.md)。

Anima 系列的 Rust 原生文生图引擎。当前为 **0.1.0-dev**，提供命令行和可嵌入的 Rust 库。两种 GPU 后端共用词元化、条件编码、DiT、采样和解码代码。推理无需 Python、WebUI、模型转换或浏览器。

标准版、2.9B、2.9B INT8 ConvRot 在 RTX 4080 SUPER 的 CUDA、Vulkan 上均已跑通。固定 Euler 样例包含各自开启与关闭 LoRA 的 12 组逐层对照。另有 FP8 E4M3FN、独立 GGUF、三合一 Turbo GGUF 加 LoRA 的双端逐层对照。完整范围见 [兼容矩阵](docs/compatibility.md)。新一轮[逐层复验](docs/regression.md)覆盖 22 组模型与适配器组合。两种 GPU 都已通过起初失败的 Euler A / Simple 与 DPM++ 2M / Normal 用例。Vulkan 使用 `--vulkan-precise` 复现相关测试，范围和残余偏差见[采样器复验](docs/solver-matrix.md)。

Euler A 和 DPM++ 2M 已用原始种子测试标准提示和超过 512 词元的加权提示。CUDA 与 Vulkan 精确模式通过 20 组对照。Vulkan 快速模式在一组长提示 DPM++ 2M 测试中未达到原阈值。需要复现时使用支持精确模式的显卡并指定 `--vulkan-precise`。

最新代码在 SM89 上支持 28/40 层的稠密 DiT 离线 LoRA。标准版 512²、12 步 DPM++ 2M 的[配对基准](docs/paired-performance.md)验证了全部 16 对 RGB，10 张热图从请求到主机 RGB 的中位耗时为 CUDA 752.400 ms、Forge 864.825 ms。CUDA 的 VAE 更慢，整卡占用也更高。此结果限于该硬件、输入和计时口径。Vulkan 独立混合精度路径的实测见[投影优化](docs/performance-optimization.md)。

[A69 Windows 开发包实测](docs/release-a69.md)覆盖 CUDA、Vulkan 和双端构建，包含 [SageAttention2 整网](docs/sage-validation.md)。8 项隔离出图与 65 组解压包自由采样全部通过，884 步 latent 与各自参考逐字节一致。历史快照见 [A62](docs/release-a62.md)、[A50](docs/release-a50.md) 和 [A33](docs/release-a33.md)。

## 选择精度

Vulkan 在 RTX 4080 SUPER 上可用环境变量 `ANIMA_VK_LARGE_EPILOGUES=1` 试验大图投影融合。[反向顺序复验](docs/vulkan-epilogues.md)中，显式 FP16 的 768²、1024² 热请求中位耗时分别降低 4.44%、9.07%。仍为显式选项。INT8 ConvRot 的现有生成路径使用 W8A16。

Rust 分步调用时，先用 `prepare_precision(&request)` 选择精度。相同提示对或相同尺寸的组件调用会复用这一选择。若需单独处理同尺寸的无关 latent，可先调用 `clear_prepared_precision()`。详见[请求与组件绑定](docs/architecture.md)。

**Auto 默认按设备、模型和请求选择。** 本机的 RTX 4080 SUPER（SM89）在高显存模式、标准 28 层或 2.9B 的 40 层稠密 BF16 权重、512×512、双分支 CFG 和两支 T5 条件均不超过 512 词元时，优先使用本机 Forge 默认的 BF16 与 SageAttention2。文本权重直接升至 FP32，Sage 使用 INT8 Q/K、FP8 V，Wan 解码使用独立 BF16 SDPA，采样器保留 FP32。单图可用 `--dump` 指定新的空目录。

标准版的 DPM++ 2M、Euler、Euler A 各跑 12、20、28 步，**567 个节点均与独立 Forge 参考逐字节一致**，包含 180 步 latent、VAE 和 RGB。详见[逐层验证](docs/numerical-validation.md)、[解码器](docs/sage-vae.md)、[内核映射](docs/forge-precision.md)与[性能实测](docs/benchmark.md)。2.9B 预览版和 Silvermoon 另有 [6 组 40 层轨迹](docs/benchmark/sage-40-a53.csv)，450 个节点与各自的 Forge 参考逐字节一致。仅验证这些实际输入和硬件。

A68 起，标准版 28 层 SM89 高显存模式在 768²、1024²、832×1216、1216×832 也可[自动启用 Sage](docs/sage-validation.md)。要求引擎创建时可用显存至少 12 GiB、DPM++ 2M Normal、无 LoRA，保留短条件和合批 CFG 要求。四份 12 步自由采样的 220 项均与 Forge 逐字节一致，含 48 步 latent。A69 Windows 开发包已包含此项。

Vulkan、其他 GPU、量化、在线或未完全匹配的 LoRA、长条件、串行 CFG、DPM SDE 及其他尺寸沿用原混合策略，设备支持时使用 FP16 注意力。每图 JSON 的 `precision` 包含生效的策略、内核和回退原因。显式 `--attention sage` 遇到不支持的设备、尺寸或适配器时会报错。要重放先前的[显式 FP16 矩阵](docs/mixed-matrix.md)，使用 `--precision auto --attention fp16`。512×384、Shift 3 的加权长提示，CUDA 与 Vulkan 的 48 个去噪 latent 与 Forge FP16 参考逐字节一致。

| 选项 | 行为 |
|---|---|
| `--precision auto` | 默认。按请求选择 SM89 BF16 Sage 或原混合策略 |
| `--precision precise` | 保留历史精确路径。Vulkan 缺少所需协作矩阵时报错 |
| `--precision fast` | 也将文本矩阵乘数转到 FP16，输出可能变化。未启用原生 FP8 |
| `--dit-precision`、`--text-precision`、`--vae-precision` | 各自可选 auto、precise、fast。整体 Precise 拒绝混合组件 |
| `--attention` | 支持 `auto`、`fp16`、`reference`、`sage`。sage 同时选择 BF16 DiT 和 VAE，显式 fp16 需要设备支持 |
| `--serial-cfg` | 强制依次执行正负条件。批量受精度、显存、尺寸和条件长度限制 |

旧选项 `--vulkan-precise` 与 `--vulkan-fast` 保留历史行为，后者和新 Fast 的计算策略不同。每图 JSON 提供 `precision` 和 `cfg_batch`，后者与生成图片数无关。库可用 `Engine::open_with_precision` 传入 `PrecisionPolicy`。需要在运行前检查具体计划时调用 `engine.prepare_precision(&request)?`，执行后可查 `engine.precision()`。精确 Vulkan 设备用 `Vulkan::with_precision(index, true)` 创建。

## 快速生成

在 PowerShell 中将 `$models` 设为包含三个模型子目录的位置。示例使用本机 Forge 的原始文件。发布包解压后在程序所在目录执行。源码构建时，可将 `$cli` 改为 `./target/release/anima-cli.exe`。

```powershell
$models = 'G:\sd-webui-forge-neo-aki-v1\sd-webui-forge-classic\models'
$cli = './anima-cli.exe'
& $cli devices
& $cli inspect --model "$models/Stable-diffusion/anima-base-v1.0.safetensors"
& $cli generate `
    --backend cuda --device 0 `
    --model "$models/Stable-diffusion/anima-base-v1.0.safetensors" `
    --text-encoder "$models/text_encoder/qwen_3_06b_base.safetensors" `
    --vae "$models/VAE/qwen_image_vae.safetensors" `
    --prompt "masterpiece, best quality, scenery, a small red cabin beside a lake, mountains, pine trees, blue sky, clouds, sunlight, reflection" `
    --negative "low quality, blurry, worst quality" `
    --width 512 --height 512 --steps 12 --cfg 4 --seed 1234 `
    --sampler euler --scheduler uniform --shift 1 --output lake.png
```

换用 Vulkan 时设置 `--backend vulkan` 并按 `devices` 选择设备编号。默认策略是 `--precision auto`，历史矩阵用 `--precision precise` 复验。使用三组件整合 GGUF 时可省略 `--text-encoder` 和 `--vae`。独立 GGUF 仍需要外置组件。详见 [权重说明](docs/weights.md)。不附模型权重，使用期间保持模型文件只读。

### 命令与参数

| 选项 | 用途 |
| --- | --- |
| `devices` | 枚举当前构建可用的 CUDA 与 Vulkan 设备 |
| `inspect --model FILE [--tensors]` | 读取原生模型目录、架构、存储类型，可列出规范化名称和形状 |
| `generate` | 写出带 UTF-8 parameters 的 RGB PNG，Ctrl+C 在采样步边界取消 |
| `benchmark --batch-size 3` | 输出逐张 JSON 统计，保存第一张图。加载与热运行口径见 [性能记录](docs/benchmark.md) |
| `validate --dump DIR --reference REF` | 导出逐层数据，与 REF 的 manifest 和 FP32 文件逐项比较。超阈值返回非零。省略 reference 时只生成诊断数据 |
| `--noise FILE` | 注入小端 FP32、NCHW 布局的初始噪声，形状为 1×16×H/8×W/8 |
| `--nv-rng` | 使用 Forge NV Philox。默认采用 Torch CPU 风格 MT19937，均由 Rust 生成 |
| `--sampler` | euler、euler-a、dpmpp-2m、dpmpp-sde |
| `--scheduler` | uniform、simple、normal、karras。shift 默认 1，建议显式指定以便对照 |
| `--batch-size N` | 在同一引擎内依次生成 N 张，seed 每张加 1，文件名加序号 |
| `--memory` | auto 根据预算选择模式。high 常驻并缓存 K/V，normal 按阶段释放，low 按需流式载入，cpu-offload 在主存缓存转换后的矩阵。所有模式的核心网络都在 GPU 上运行 |

图像宽高须为 16 的倍数。可输入 `(mountains:1.25)` 和嵌套括号。长提示不会在 512 个词元处截断。单条提示限制 32768 词元，实际可用尺寸和长度由设备资源决定。

### LoRA

`--lora "D:/adapters/style.safetensors:0.85"` 可重复，支持 0、负值和大于 1 的强度。也可以在正向提示中写 `<lora:style:0.85>` 配合 `--lora-dir D:/adapters`，子目录名可写成相对路径。程序会报告命中数和未匹配模块。默认在原始输入上执行低秩增量。浮点底模可用 `--merge-lora` 生成独立的合并缓存。在符合上方条件的 SM89 上，仅完整匹配自注意力、交叉注意力和 MLP 稠密投影的离线合并可进入 Sage。在线增量仍选常规路径。完整投影合并要额外占用约 3.28 或 4.69 GiB 主机内存，见[缓存与切换](docs/architecture.md)。量化底模保持打包存储，使用默认低秩分支。LoKr 和 DoRA 会明确拒绝。

## 构建

使用稳定 Rust 与系统 C++17 编译器。Vulkan 着色器由构建脚本在编译期生成，使用时只需要系统 Vulkan 1.1 以上驱动。Windows 打包版已内嵌 CUDA PTX，运行时需要 NVIDIA 驱动、cuBLAS 12 及其依赖。普通 Cargo 构建默认还需 NVRTC 12。希望在构建时嵌入 PTX，可在安装有 CUDA 12.6 的构建机设置 `$env:ANIMA_EMBED_PTX = "1"`。Vulkan-only 构建不需要 NVIDIA 组件。Windows GNU 已实测，Linux x86_64 和 ARM64 已交叉类型检查，其他环境详见兼容矩阵。

```sh
cargo build --locked --release -p anima-cli
cargo build --locked --release -p anima-cli --no-default-features --features vulkan
cargo build --locked --release -p anima-cli --no-default-features --features cuda
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

三条构建命令输出到同一个目录，按目标任选一条。设备测试需要在真实硬件上额外执行 `cargo test --release -p anima-cuda -- --ignored` 或 `cargo test --release -p anima-vulkan -- --ignored`。

Windows x64 发行包可以从仓库根目录用 PowerShell 7 重建。运行 `./tools/package.ps1 -Flavor dual`，或者将参数设为 `cuda`、`vulkan`。程序、文档、许可证与可执行文件的 SHA256 清单位于 `artifacts/packages` 下的压缩包中。程序直接使用原始模型文件，发行包不含权重。在已具备三种压缩包、CUDA 12.6 及 DPM++ 2M 参考的 Windows 开发机上，可运行 `./tools/check-package.ps1 -Packages artifacts/packages -Reference artifacts/solver-dpmpp-2m/ref -Out artifacts/zip-check`。该脚本限制子进程 PATH，核对二进制摘要和出图结果，并记录实际加载模块。在 SM89 上另有完整 Forge 默认参考时，加上 `-ExactSteps -SageReference artifacts/mp/large/bf16-block-01`，四组 Precise 会逐步核对 latent，双端版及 CUDA-only 还会用默认 Auto 复验全部 55 项 BF16 轨迹。启用 40 层的新版程序还可同时添加 `-Sage40Reference artifacts/mp/large/bf16-29b-01`，再各核对 67 个节点。复现实验所需的 tools 目录随源码提供。

## Rust 集成

在你的项目中使用 path 依赖引入 `anima-model`、`anima-cuda` 或 `anima-vulkan` 和 `anyhow`。示例展示一个常驻实例。

```rust
use anima_model::{Engine, Memory, Request};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let gpu = anima_cuda::Cuda::new(0)?;
    let mut engine = Engine::open(
        gpu,
        Path::new("anima-base-v1.0.safetensors"),
        Some(Path::new("qwen_3_06b_base.safetensors")),
        Some(Path::new("qwen_image_vae.safetensors")),
        Memory::Auto,
    )?;
    engine.set_loras(&[("style.safetensors".into(), 0.6)])?;
    let req = Request { prompt: "watercolor, sunrise over a lake".into(),
                        seed: 114514, ..Request::default() };
    let image = engine.generate(&req, |done, total| {
        eprintln!("{done}/{total}");
        true
    })?;
    image.save(Path::new("lake.png"), &req.prompt)?;
    engine.set_loras(&[])?;
    engine.trim()?;
    Ok(())
}
```

返回 false 会取消生成。用 `set_loras` 替换或卸载适配器，`merge_loras` 走合并缓存，`memory` 返回跟踪的当前和峰值字节数。库中显式使用 Precise 时，Vulkan 设备应通过 `Vulkan::with_precision(index, true)?` 创建，再将 `PrecisionPolicy { mode: Precision::Precise, ..Default::default() }` 传给 `Engine::open_with_precision`。已创建的设备不会被重新配置。API 在开发期间可能变化。

## 文档

[Forge 与原生计时](docs/benchmark.md) · [架构与安全约束](docs/architecture.md) · [逐层验证](docs/numerical-validation.md) · [采样器](docs/samplers.md) · [Vulkan](docs/vulkan.md) · [版本记录](CHANGELOG.md) · [路线](ROADMAP.md) · [第三方说明](THIRD_PARTY.md)

