# v0.1.0 验收矩阵

状态为开发版。结果限于下表的权重、设备、推理精度与采样设置。每一格的链接指向该组合的逐层原生数值报告。

## RTX 4080 SUPER 双后端

标准版、2.9B 和 INT8 ConvRot 使用完全相同的 512×512、12 步 Euler / Uniform、shift 1、CFG 4、seed 1234。分别使用每个模型自己的 Python 参考。LoRA 是强度 0.6 的同一标准 28 层适配器，映射到 40 层由实际 Forge 映射表决定。固定输入、阈值及第一次验收见 [数值验证](numerical-validation.md)。下表为切换 CUDA 长序列算法、增加 K/V 缓存后的复验，包含 756 个通过的节点，数值为 RGB PSNR dB / SSIM。

| 权重 | CUDA | CUDA + LoRA | Vulkan | Vulkan + LoRA |
| --- | --- | --- | --- | --- |
| 标准版 BF16 | [36.946 / .982679](final/cuda.csv) | [41.445 / .992596](final/cuda_lora.csv) | [39.776 / .991528](final/vulkan.csv) | [37.877 / .985229](final/vulkan_lora.csv) |
| 2.9B BF16 | [38.703 / .986973](final/cuda29.csv) | [42.726 / .994801](final/cuda29_lora.csv) | [40.739 / .993001](final/vulkan29.csv) | [41.133 / .992791](final/vulkan29_lora.csv) |
| 2.9B INT8 | [38.037 / .987969](final/cuda8.csv) | [40.531 / .991828](final/cuda8_lora.csv) | [34.857 / .977723](final/vulkan8.csv) | [41.660 / .993156](final/vulkan8_lora.csv) |

这轮使用独立构建的 `check2.exe`。随后默认后端只调整 CUDA 库探测、显存暂存统计和可选 Vulkan 协作矩阵代码。另用双后端交付程序在标准版执行 [1024² 28 步逐层对照](final/1024.csv)，CFG 4.5、seed 114514，两端各自生成 CPU 初始噪声。结果 40.938 dB / .994389，开启和关闭转储的两张 PNG 字节完全一致。另见 [热切换、低显存和连续生成](benchmark.md)。

### 特定测试与边界

| 路径 | 已测范围 | 验收边界 |
| --- | --- | --- |
| 社区 silvermoonmix 2.9B | CUDA 512²，12 步生成 | 只做图像输出检查 |
| GGUF Q4_K_S，混合 Q4_K 与 Q5_K | CUDA 512²，Intel UHD 770 Vulkan 256² | 文本、块解码与出图，整图同权重数值未验收 |
| 三合一 Turbo GGUF | CUDA 512²，8 步，仅指定单一文件 | 1189 张量核对和出图，详见[原生权重](weights.md) |
| FP32、FP16、BF16、FP8 E4M3FN / E5M2 | 加载和类型转换 | 真实 FP8 整模、硬件 FP8 乘法未验证 |
| Q8_0 / Q6_K / Q5_K / Q4_K | CUDA 和 Vulkan 块解码及矩阵运算 | 仅列出实际使用的 GGUF 类型。没有要求用户重新量化 |
| LoRA | up/down、A/B、负权重、大于 1、热切换、合并缓存 | LoKr、DoRA、LoCon 中间卷积权重会报错。含文本编码器的适配器已核对映射，完整图像差分未测 |
| Vulkan 协作矩阵 | 实验构建通过标准版 512²，40.610 dB / .992067 | 其他权重仍使用或混用通用 GPU 路径，见 [Vulkan](vulkan.md) |
| 3.8B | 只识别权重目录 | 52 层专用连接器未按 28/40 层执行 |
| 非 Euler 采样 | DPM++ SDE/Karras 的一组全模型通过，Euler A 与 DPM++ 2M 的短步数例未通过 | [诊断与逐步隔离](samplers.md)，未放宽阈值 |
| 设备及平台 | Windows x86_64 RTX 4080 SUPER，Intel UHD 770 部分测试 | RTX 2080 Ti 22GB、AMD、Linux 实机（x86_64 已通过 cargo check）、ARM64 及其他显存容量未验证 |

运行 `./tools/matrix.ps1` 可在已有六份参考 manifest 的本机重跑两后端并为失败组合返回非零状态。转储会占用数 GiB 存储，使用独立的输出目录。

