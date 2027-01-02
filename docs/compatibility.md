# v0.1.0 验收矩阵

[A97](sage-text-memory.md) 是显式 CUDA 构建特性。实卡验证覆盖 Windows SM89 稠密 Sage。ConvRot256 保留主机条件交接，Vulkan 和 Precise 不走同流转换。旧包验收范围不变。

[A88](release-a88.md) 在 SM89 上通过双端、CUDA-only、Vulkan-only 解压检查。仅两个含 CUDA 的程序支持显式 Sage INT8。

A81 在 SM89 验证了标准版、2.9B、社区 40 层、单个与多个 LoRA、四种大图的原有 Auto 范围。Linux x86_64 与 AArch64 完成工作区 cargo check，运行与驱动兼容性仍未验证。

2027-01-02，`native_models` 复核 2.9B INT8 实模的全部 40 块，每块 16 个矩阵的组长为 256，原始数据和行比例长度符合形状。该项只验证加载。默认整网 INT8 使用 W8A16。显式 [W8A8](convrot-block.md) 通过 SM89、512²、合批 CFG、无 LoRA 的三种整网对照。该路线不适用于 Vulkan、SM75 或任意 INT8 文件。

[A69 Windows 开发包](release-a69.md)在实测 SM89 设备上完成三个发行组合的隔离出图。双端包独立重跑 65 条轨迹，含四种大尺寸 CUDA Auto。该结果不外推至其他系统和架构。

[A50 Windows 运行包](release-a50.md)已在 RTX 4080 SUPER 上解压、枚举设备并实测。合计 49 组自由采样的逐节点报告与各自精度的历史基线相同。

## 区分参考精度

当前为开发版。A47 起，默认 Auto 在符合条件的 CUDA SM89 请求上优先选择与 Forge 缺省配置对应的 BF16 Sage 管线。其他请求沿用各后端的基础计划。以运行 JSON 的 `precision.sage`、`dit`、`attention`、`fallback`、显存模式和 `cfg_batch` 确认实际执行路径。相同的 `--precision auto` 可能对应不同参考，详见[精度映射](forge-precision.md)。

| 范围 | 选路与限制 | 已有验证 |
|---|---|---|
| CUDA SM89 BF16 | 自动选择要求全部精度和注意力为 Auto，实际 High，28 或 40 块、稠密 BF16 组件、无不支持的主干偏置。单图 512²，正负条件各至多 512 个 T5 词元，合批 CFG，CFG 不等于 1，无 LoRA 或仅离线合并十类 DiT 投影 | A46 显式 Sage 三组各 55/55 节点逐字节一致，见[解码和自由采样](sage-vae.md) |
| CUDA SM89 Sage 大尺寸 | 768²、1024²、832×1216、1216×832。Auto 在上述 28 块稠密短条件、双分支、高显存基础上还要求初始化时至少 12 GiB 可用显存、无 LoRA 和 DPM++ 2M Normal | [标准版 12 步实测](sage-validation.md) A64 显式 Sage 为 214/220 项全等，A68s Auto 为 220/220。其他大尺寸组合待验证 |
| 其他 CUDA 请求 | 量化、在线 LoRA、存在未匹配或非 DiT 投影的 LoRA、长条件、未列尺寸、串行 CFG、CFG=1、DPM++ SDE、非 High 显存模式等不自动进入 Sage。指定 `--attention sage` 要求使用该管线，不会静默改选 | 常规 FP16 记录见[混合矩阵](mixed-matrix.md)。SM75 保留原生 CUDA 路径，本轮无实机通过记录 |
| Vulkan | 继续使用独立 Vulkan 着色器。Vulkan-only 编译无需 CUDA Toolkit，显式 Sage 不可用 | [设备与数值边界](vulkan.md)。本轮 AMD、Intel 和 Linux GPU 尚无同条件通过记录 |
| 复现旧精度 | 支持混合注意力时，`--precision auto --attention fp16` 固定旧 FP16 对照路径。高精度回归使用 `--precision precise`，Vulkan 也可使用原 `--vulkan-precise` | [历史求解器矩阵](solver-matrix.md)与[独立阈值验证](numerical-validation.md) |

下方历史回归的结果限于表内的权重、设备、推理精度与采样设置。各链接指向该组合的逐层数值报告。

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
| FP32、FP16、BF16、FP8 E4M3FN / E5M2 | 加载、类型转换与缩放矩阵测试 | E5M2 仅验证算子。模型权重原生 FP8 GEMM 仍未验收，Sage 的硬件 E4M3 乘法用于注意力 PV |
| Q8_0 / Q6_K / Q5_K / Q4_K | CUDA 和 Vulkan 块解码及矩阵运算 | 仅列出实际使用的 GGUF 类型。没有要求用户重新量化 |
| LoRA | up/down、A/B、负权重、大于 1、热切换、合并缓存 | LoKr、DoRA、LoCon 中间卷积权重会报错。文本侧的独立验证范围见 [Qwen LoRA](text-lora.md) |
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

A31 标准版长提示实测覆盖 687 个 Qwen 词元和 781 个 T5 词元，Shift 3，显式 FP16，双端各两组自由采样通过。详见[长文本回归](mixed-matrix.md)。该 T5 长度超出 Sage 整图的支持范围，Auto 使用常规路径并保留完整条件。

## CUDA SM89 的 Sage 验收边界

RTX 4080 SUPER、标准版 BF16、Qwen3 0.6B 和 BF16 Wan VAE。文本稠密层从原权重扩到 FP32，DiT 使用 cuBLASLt 与 SageAttention 2，VAE 使用 BF16 卷积和独立 SDPA。A46 的三组 CLI 验证使用 CPU seed 1234、12 步、shift 1、CFG 4，分别是 DPM++ 2M / Normal、Euler / Uniform、Euler A / Simple。与默认 Forge 的 [165 项逐字节对照](sage-vae.md)限于这些配置。自动选择不代表其他尺寸、提示、权重或软件版本已获得同等级别的数值验证。

同一引擎按请求重新检查条件。切换到常规路径会释放 Sage 管线并使旧权重和提示缓存失效。每次上传条件前清空前一张图的交叉注意力 K/V，包括取消或失败后的下一次生成。已进入前向计算后发生错误会直接返回。具体行为与诊断字段见[架构说明](architecture.md)。
## A53 自动选择 40 层

A50 解压快照之后，SM89 上的 40 层稠密 BF16 模型也可在 512²、高显存、合批 CFG、两支 T5 不超过 512、无 LoRA、非 DPM SDE 时自动选择 Sage。自动内存预算沿用 40 层对应的高显存档。实际计算层数见 `precision.dit_blocks`。标准版、2.9B 预览版和 Silvermoon 已验证。它们的文件及加载结果见 [Forge 精度映射](forge-precision.md)。其他微调文件仍需按实际模型核查。

| 参考模型 | DPM++ 2M Normal 12 步 | Euler Uniform 20 步 | Euler A Simple 28 步 |
|---|---|---|---|
| 2.9B preview v1 | seed 1234，67/67 | seed 6301，75/75 | seed 6302，83/83 |
| Silvermoon v2329B | seed 1234，67/67 | seed 6311，75/75 | seed 6312，83/83 |

独立 CPU 随机源、Shift 1、CFG 4。所有单元格均为逐字节一致项数，保留全部 40 层、两路预测、每步 latent、VAE 与 RGB。合计 450 项，其中 120 项为去噪步。[逐项结果](benchmark/sage-40-a53.csv)与 `artifacts/mp/large/sage-matrix-a53-40` 对应。另在同一程序上复验标准 28 层的三种 12 步求解器，165 项全部逐字节一致，见 `sage-matrix-a53-28`。
A61 的联合 DiT、Qwen 秩 8 LoRA 在标准版显式 FP16 上已通过双端自由采样，CUDA Auto 确认选择与显式 FP16 一致的基础计划，见[文本分支验收](text-lora.md)。默认 BF16 Sage 对含文本矩阵的合并继续回退。旧版长提示诊断开关仅用于[分项复验](vulkan.md)。

## Linux 交叉链接与离线检查

2027-01-02 在 Windows x64 用稳定 Rust、GNU readelf 和 Zig 0.14.1 对 A87 同版推理代码做了六次 release 链接。目标是 Linux GNU x86_64 和 AArch64，各自构建 Vulkan-only、CUDA-only 和双端。Zig 目标指定 glibc 2.31。交叉链接时出现忽略旧链接优化选项 1 的警告。输出在 `artifacts/a81/linux-qa87`，包含每次构建日志、二进制和审计清单。

在已安装 `x86_64-unknown-linux-gnu`、`aarch64-unknown-linux-gnu` 目标的构建机上，使用全新的输出目录。CUDA 组合在构建时需要可用的 NVRTC。Zig 路径由本机安装决定。

```powershell
& $py -I -B tools/cross_linux.py --zig $zig --out $new --jobs 6
& $py -I -B tools/cross_linux.py --out $new --verify-only
```

两次检查均通过。ELF64 小端 PIE 的目标机器、解释器、依赖库及无额外搜索路径符合预期。两个 Vulkan-only 程序都没有 CUDA 驱动与 Lt 符号标记或三类嵌入 PTX 标记。四个含 CUDA 的程序分别找到 SM75、SM80、SM89 的 PTX 目标标记 1、2、3 次。运行时动态库按需加载，离线扫描无法验证驱动、设备或着色器。未在 Linux 实机执行，未做 Linux 发行或系统最低版本承诺。
