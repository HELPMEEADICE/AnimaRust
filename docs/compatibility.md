# v0.1.0 验收矩阵

## 区分参考精度

下方既有回归覆盖历史精度。当前默认 Auto 的硬件和模型覆盖请单独查阅[混合矩阵](mixed-matrix.md)。本轮实测为 SM89，SM75、AMD、Intel 和 Linux GPU 尚无本轮通过记录。能加载量化文件不等于执行原生 FP8 或整数矩阵乘法。

状态为开发版。结果限于下表的权重、设备、推理精度与采样设置。每一格的链接指向该组合的逐层原生数值报告。

## 本轮结果

[22 组模型回归](regression.md)涵盖以下模型、LoRA 和量化组合。两端的 1,322 个校验节点均达到既有误差要求。新增 [Qwen 文本 LoRA](text-lora.md)、[独立 GGUF 与 LoRA](gguf-lora.md)、[原生随机流采样](solver-matrix.md) 对照。短步数 DPM++ 2M 对舍入次序敏感，Vulkan 快速模式的 Euler 数值结果不能直接推广至其他求解器。CLI 对 Euler A 和 DPM++ 2M 自动检测精确路径的硬件能力。

## RTX 4080 SUPER 双后端初次复验

标准版、2.9B 和 INT8 ConvRot 使用完全相同的 512×512、12 步 Euler / Uniform、shift 1、CFG 4、seed 1234。分别使用每个模型自己的 Python 参考。LoRA 是强度 0.6 的同一标准 28 层适配器，映射到 40 层由实际 Forge 映射表决定。固定输入、阈值及第一次验收见 [数值验证](numerical-validation.md)。下表为切换 CUDA 长序列算法、增加 K/V 缓存后的复验，包含 756 个通过的节点，数值为 RGB PSNR dB / SSIM。

| 权重 | CUDA | CUDA + LoRA | Vulkan | Vulkan + LoRA |
| --- | --- | --- | --- | --- |
| 标准版 BF16 | [36.946 / .982679](final/cuda.csv) | [41.445 / .992596](final/cuda_lora.csv) | [39.776 / .991528](final/vulkan.csv) | [37.877 / .985229](final/vulkan_lora.csv) |
| 2.9B BF16 | [38.703 / .986973](final/cuda29.csv) | [42.726 / .994801](final/cuda29_lora.csv) | [40.739 / .993001](final/vulkan29.csv) | [41.133 / .992791](final/vulkan29_lora.csv) |
| 2.9B INT8 | [38.037 / .987969](final/cuda8.csv) | [40.531 / .991828](final/cuda8_lora.csv) | [34.857 / .977723](final/vulkan8.csv) | [41.660 / .993156](final/vulkan8_lora.csv) |

初始报告来自独立构建的 `check2.exe`。加入压缩 FP8 支持后，使用双后端交付程序复验，并在标准版执行 [1024² 28 步逐层对照](final/1024.csv)，CFG 4.5、seed 114514，两端各自生成 CPU 初始噪声。结果 40.938 dB / .994389，开启和关闭转储的两张 PNG 字节完全一致。另见 [热切换、低显存和连续生成](benchmark.md)。

## 同权重补充矩阵

所有组合均在 RTX 4080 SUPER 运行，按[同一阈值](../tools/fp16-flow.json)逐层对照并核对保存的 PNG。表内为 RGB PSNR dB / SSIM。除最后一行外，参数沿用上表。每组两端各执行一次，共 566 个对照节点。不同权重之间的模型质量差异不纳入这组分数。

| 权重 | CUDA | Vulkan | LoRA |
| --- | --- | --- | --- |
| 社区微调 silvermoonmix 2.9B | [42.589 / .994528](final/cudasilver.csv) | [41.408 / .993165](final/vulkansilver.csv) | 关闭 |
| 标准版 FP8 E4M3FN | [36.353 / .983616](final/cudafp8.csv) | [37.088 / .985913](final/vulkanfp8.csv) | 关闭 |
| 标准版 FP8 E4M3FN | [42.655 / .994800](final/cudafp8_lora.csv) | [40.363 / .991618](final/vulkanfp8_lora.csv) | 0.6 |
| 标准版 GGUF Q4_K_S | [46.294 / .996580](final/cudagguf.csv) | [42.662 / .993244](final/vulkangguf.csv) | 关闭 |
| 三合一 Turbo GGUF Q4_K | [48.738 / .998676](final/cudaaio_lora.csv) | [46.055 / .997833](final/vulkanaio_lora.csv) | 0.35 |

Turbo 使用内置文本编码器及 VAE，512×512，8 步，CFG 1，seed 1234。风格 LoRA `jinchi_style_anima_v1.safetensors` 命中 280 个投影，无未匹配项或形状错误。另使用解压后的双后端 CLI 在精简 PATH 下独立生成灯塔图，无 Python 环境路径。该次两端 RGB 互比为 49.735 dB / .998775。上表分数均相对于独立 Python 参考。[模型哈希与格式](weights.md)和[重放命令](numerical-validation.md)提供复现细节。

### 特定测试与边界

| 路径 | 已测范围 | 验收边界 |
| --- | --- | --- |
| 社区微调 | 40 层 silvermoonmix 在上表通过 | 未逐一验收其他微调 |
| GGUF Q4_K_S，混合 Q4_K 与 Q5_K | NVIDIA 两端 512²，Intel UHD 770 Vulkan 256² | Intel 仅完成出图检查 |
| 三合一 Turbo GGUF | 1189 张量核对和双端出图 | 未验证真实三合一 SafeTensors |
| FP32、FP16、BF16、FP8 E4M3FN / E5M2 | 加载、类型转换与缩放矩阵测试 | E5M2 仅验证算子。未使用硬件 FP8 乘法 |
| Q8_0 / Q6_K / Q5_K / Q4_K | CUDA 和 Vulkan 块解码及矩阵运算 | 仅列出实际使用的 GGUF 类型。没有要求用户重新量化 |
| LoRA | up/down、A/B、负权重、大于 1、热切换、合并缓存 | LoKr、DoRA、LoCon 中间卷积权重会报错。含文本编码器的适配器已核对映射，完整图像差分未测 |
| Vulkan 协作矩阵 | 实验构建通过标准版 512²，40.610 dB / .992067 | 其他权重仍使用或混用通用 GPU 路径，见 [Vulkan](vulkan.md) |
| 3.8B | 只识别权重目录 | 52 层专用连接器未按 28/40 层执行 |
| 非 Euler 采样 | DPM++ SDE/Karras 的一组全模型通过，Euler A 与 DPM++ 2M 原始短步数样例已在两端通过 | [扩展对照](solver-matrix.md)，Vulkan 需精确模式 |
| 设备及平台 | Windows x86_64 RTX 4080 SUPER，Intel UHD 770 部分测试 | RTX 2080 Ti 22GB、AMD、Linux 实机及其他显存容量未验证。Linux x86_64 和 ARM64 均通过 cargo check |

运行 `./tools/matrix.ps1` 可在已有六份参考 manifest 的本机重跑两后端并为失败组合返回非零状态。转储会占用数 GiB 存储，使用独立的输出目录。
## 标准、40 块模型和多适配器的混合精度复验

实测硬件和参考配置见[混合矩阵](mixed-matrix.md)。相同模型文件、种子 1234、12 步 DPM++ 2M / Normal、512² 合批 CFG。A16 的 2.9B 与社区模型均为 40 块，各端均通过全部 67 项，其中 65 项逐字节一致。A18 双 LoRA 离线合并均通过 55 项，其中 53 项逐字节一致。没有将这些结果外推到在线低秩、量化或其他硬件。

| 检查点与适配器 | Forge 参考 | CUDA PSNR dB | Vulkan PSNR dB |
|---|---|---:|---:|
| Anima-2.9B-preview-v1 | `fp16-29b` | 63.11 | 63.16 |
| Silvermoon Mix Anima Evolved v23 2.9B BF16 | `fp16-community` | 63.74 | 63.72 |
| 标准 + jinchi 0.6 + BlueArchiveStyleB1 0.35 | `fp16-multi` | 63.50 | 63.55 |
A31 标准版长提示实测覆盖 687 个 Qwen 词元和 781 个 T5 词元，Shift 3，显式 FP16，双端各两组自由采样通过。详见[长文本回归](mixed-matrix.md)。BF16/SageAttention2、其他头尺寸和其他设备尚需独立验证。
## 实验性 CUDA Sage

仅在 SM89 上验证标准 28 层 BF16 模型、Qwen3 0.6B、BF16 Wan VAE 和 512×512 单图。文本使用原权重升至 FP32，DiT 使用 cuBLASLt 与 SageAttention2，VAE 使用 BF16 卷积和单独的 SDPA。Sage 的 E4M3 MMA 只负责 PV，模型 FP8 权重原生 GEMM 仍待完成。显式 Sage 拒绝超出支持范围的配置。其他设备和 Vulkan 继续使用既有策略。详见 [CLI 结果](numerical-validation.md)。
