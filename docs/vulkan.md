# Vulkan Compute 后端

## 构建与运行

在项目根目录执行下列命令。编译机需要 Rust 和 C++17 编译器。Cargo 的构建脚本使用 glslang 离线编译 GLSL，生成的 SPIR-V 直接嵌入二进制。运行时通过 ash 加载系统 Vulkan 驱动。Vulkan 独立构建无需 CUDA Toolkit、Vulkan SDK 或外置着色器文件。

```powershell
cargo build --release -p anima-cli --no-default-features --features vulkan
./target/release/anima-cli.exe devices
```

生成时指定 `--backend vulkan --device 0`。设备列表优先列出独立 GPU，过滤 Vulkan CPU 实现。要求 Vulkan 1.1、计算队列、每工作组至少 256 个调用，且 X 维支持 256 个调用。单个缓冲区受设备的 `maxStorageBufferRange` 限制。设备不满足要求时会报错。

CLI 默认 Auto，采样器不再切换精度。支持 32 通道子组、交换、FP16 协作矩阵和至少 24 KiB 共享内存时可用混合注意力。能力不足时使用原有的 GPU 注意力。请查看 JSON 中的 `precision.attention`，旧 `vulkan_precise` 仅表示精确内核。

| 选择方式 | CLI | Rust 设备与策略 |
|---|---|---|
| 自动 | `--precision auto` | `Vulkan::new(index)`，默认策略 |
| 强制精确 | `--precision precise` 或 `--vulkan-precise` | `Vulkan::with_precision(index, true)`，Precise |
| 旧快速 | `--vulkan-fast` | `Vulkan::with_precision(index, false)`，历史高精度激活 |

精确模式需要 32 通道子组、子组算术和交换、FP16 协作矩阵的 16×16×16 和 16×8×8 两种形状、FP32 累加、至少 20 KiB 共享内存。自动选择只检查硬件特性，驱动错误或内核执行错误会返回调用者。精确模式用于缩小与特定参考实现的数值差异，无法保证任意模型、驱动及分辨率的逐位一致性。

## 计算路径

- 模型、激活和权重进入相同的 `Backend` 接口。FP32 激活仅在进入矩阵乘法时舍入为 FP16，累加和残差使用 FP32。通用 GEMM 的工作组为 16×16，每个线程计算 4×4 输出，步进为 16 个输入通道。两个操作数打包后写入共享内存，保证着色器编译器无法直接消去半精度舍入。
- INT8 ConvRot 按 256 个特征分组，在共享内存执行四级 Hadamard 旋转。GEMM 直接读取带符号字节和逐行缩放系数。Q8_0、Q4_K、Q5_K、Q6_K 也在 GEMM 分块读取时解包，量化矩阵常驻数据保持紧凑。布局依据 GGML 的 [块定义](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) 和 [参考解码](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c)。
- 注意力通过在线 softmax 累加，避免生成完整的序列长度平方矩阵。32 通道子组支持算术归约时，按 64、128、384 三种 head dimension 编译专用内核。相邻子组计算同一个头的相邻查询，复用 K/V 缓存。其他宽度使用工作组共享内存归约，最大支持 384。Intel UHD 770 在驱动 101.6129 上执行 384 维专用内核时出现部分输出缺失，因此 Intel GPU 在该维度上使用通用归约。
- 在 NVIDIA 设备上，后端自动检测 [VK_KHR_cooperative_matrix](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html)、FP16 算术、Vulkan 内存模型、32 通道子组和设备枚举的 16×16×16 FP16 乘数、FP32 累加矩阵。其他厂商的设备可在构建时用 `--features vulkan,anima-vulkan/cooperative-matrix` 试用同样的能力检测。设置 `ANIMA_VULKAN_PORTABLE=1` 可在进程内强制选择通用 GPU 路径。库调用者可通过 `Vulkan::cooperative_matrix()` 查询设备执行路径。
- 启用协作矩阵后，FP16 GEMM 需要 M 大于 1，N 为 64 的倍数，K 为 32 的倍数。每个工作组计算 64×64 输出，以 16 字节向量读取权重，分块存入共享内存。每行 32 个半精度数后留出一个向量的填充，避免相邻行总是访问相同存储组。N 不超过 8192 时，允许 M 的最后一个分块不足 64 行，设备分配留出写回空间，对外仅暴露原始逻辑长度。量化权重、其他形状及不支持的设备继续走通用 GPU 内核。
- 输入投影 K=68 使用专用加载。最前面的四个通道与四个零组成第一个分组，最后一个不完整分块仍保留所有有效值。时间嵌入和调制层的单行投影采用 8、16 或 32 通道的并行点积。
- 快速模式对 128 维非因果注意力使用 FP32 分块内核。每个子组计算同一头的四行查询，每次读取两行键和值并更新在线 softmax。查询数不能被 4 整除或键数为奇数时沿用单行子组内核。

### 精确模式

支持 16×8×8 及所需子组能力的设备在快速模式中为不超过 64 个查询和 64 个键的等头数文本适配器使用补偿乘积。精确模式去掉这个长度限制，还对 DiT 的 128 维等头数非因果注意力启用补偿乘积，并为已测尺寸选取与参考对应的 K 轴分段方式。每个子组以 16 个查询为单位分块处理 64 或 128 个键及其值，在线合并最大值、分母及未归一化的输出。

精确模式对 33 至 1024 个词元的 Qwen 因果注意力使用四个子组。每个子组按 32 键间隔分配分数，按最大值归一化，再对每个通道按键顺序做加权求和。共享存储固定为 16 KiB。超过该长度时走在线注意力。见[长提示与快速模式对照](solver-matrix.md)。

补偿乘积将每个 FP32 输入拆为高位和余数。在 FP32 累加器中依次加入余数乘高位、高位乘余数、高位乘高位三项。每项均使用两次互补掩码的 16×8×8 FP16 协作矩阵乘法，重现参考端 TF32 每四个乘积的舍入位置。用二次幂动态调整输入范围，softmax 权重单独放大 32768 倍。在 128 维 DiT 中，每行每 8 个概率还会按该组最大值额外放大至多 2⁵⁶ 倍，累加器在乘加前后同步缩放，分母仍按原始概率计算。内核与验证方法见 [SDPA](sdpa.md)。

DiT 以四个相邻的 8 列分块复用一次拆分的查询或概率。每行的两个通道并行计算最大值和分母，保留原来的四条求和链。键序列长度为 512 时，扫描幅值的同时检查每个注意力头的 K 和 V。最后一个非零位置在前 32 个键内时只计算这 32 项，在第 33 至 127 个键内时计算前 128 项。尾部的零键依然以零分参与最大值计算，并逐组累加对分母的贡献。其他情况保留完整序列，避免截掉长提示词、带偏置投影或 LoRA 的有效信息。`attention_padding` 在第 512 个键加入与所有查询正交的分量来强制运行完整计算，比较有无跳过尾部时的结果。

用标准版、512×512、种子 1234、CFG 4、shift 3、20 步 DPM++ 2M 和 Normal 调度器进行回归。固定缩放时，第 6 步正向第 23 块和负向第 27 块的自注意力均有一个输出跨过 FP16 舍入边界。这两块的 Q、K、V 与 CUDA 逐值相同，最小 softmax 权重低于 10⁻¹⁷。加入分组缩放后，两个注意力输出共 4,194,304 个 FP32 元素与 CUDA 逐值相等，全部 20 份潜变量也逐值相等。实卡测试 `attention_tail` 另用一组小概率乘以非零 V 检查下溢。

精确模式的额外乘加、共享内存访问和分段求和增加了耗时。可通过 `Vulkan::compensated_attention(dim)` 查看设备是否启用了对应宽度的内核。`Vulkan::new(index)` 仍默认使用快速模式。设置 `ANIMA_VULKAN_SDPA=1` 可让该构造函数强制使用精确模式，设为 `0` 会选择快速模式并关闭文本适配器补偿乘积。显式 CLI 模式开关优先于环境变量，两种开关不能同时使用。

RTX 4080 SUPER 上的独占实验采用 `tools/benchmark.ps1 -VulkanPrecise -Solver euler` 的标准版 512×512、12 步、CFG 4、shift 1 设置。相对于 `a006021`，向量读取、四分块复用、双通道归约和零尾跳过的组合原型将后两张的平均去噪时间从 7.824 秒降到 3.899 秒，吞吐量从 1.534 提升至 3.077 it/s，峰值跟踪分配均为 6710.4 MiB。首张 PNG 的 SHA-256 一致，另测 20 步 DPM++ 2M 的潜变量与 CUDA 逐值一致。正式实现额外同步了概率写回前的跨通道访问。最终性能以[端到端基准](benchmark.md)为准。

### 文本与归一化的舍入顺序

支持协作矩阵和 32 通道子组交换的设备还启用下列路径。

- 连续四个标量组成一次向量读取，AdaLN 使用 Welford 均值和平方差合并。仅当每个线程处理的元素数相同时启用该 AdaLN 路径。RMSNorm 可处理向量末尾的空线程。
- 位置表在 GPU 上按象限约减角度。Qwen 的频率根据拆成两个 FP32 的 `log2(theta)` 求幂，适配器只上传在主机生成的 32 项逆频率常量。Qwen 和适配器分别使用融合和分离的旋转乘加。
- Qwen 的短因果注意力由一个子组计算一行，Q/K 对称缩放。2 至 16 个词元时将点积分成 16 组，值向量分成四段。17 至 32 个词元时按原顺序累加。SiLU 和短序列 softmax 在求指数前约减参数，并用余数修正浮点除法。
- 17 至 32 行、输出宽度 1024、输入宽度 2048 或 3072 的 Qwen 投影分两段沿 K 轴并行求积，以 FP32 相加。在当前机器上，直接累加整行与参考结果的最大绝对差为 9.06×10⁻⁶，分两段求积后首层输出投影完全一致。该求和顺序取自 RTX 4080 SUPER 上的 PyTorch 2.10 对照，其他驱动、矩阵尺寸和设备可能选择不同的归约算法。
- DiT 的融合 RMSNorm 和 RoPE 将 128 个元素分成四组。先合并每个 32 元素分组内的平方和，再合并组间结果。调制与门控残差保持独立舍入。DPM++ 2M 在设备端计算非零 sigma 区间的三项 FP32 系数。在 RTX 4080 SUPER 上，Normal、Uniform、Simple、Karras 共 52,052 个采样区间的 156,156 个系数均与 PyTorch CUDA 参考逐位相等。

## 显存与同步

一个设备上下文拥有一条计算队列、可复用的命令缓冲区、描述符池和进程内管线缓存。每次提交最多记录 256 条命令。累计传输达到 128 MiB 或计算输出达到 768 MiB 后，在记录下一条命令之前提交。读回和显式同步均等待 fence 完成。当前实现对每个算子使用计算及传输阶段的内存屏障，尚未进行跨队列并发。

`memory()` 统计分配器分给缓冲区的当前和峰值字节数，包含暂存区、待完成命令和最多 512 MiB 的可复用缓冲区。驱动开销和分配器保留的整块堆内存未计入。用 `trim()` 等待设备并释放未使用的缓冲区后，可比较多次切换 LoRA 的存活分配。`available_bytes()` 使用最大设备本地堆的 `VK_EXT_memory_budget` 预算减去用量，无扩展时按堆容量减去本后端跟踪的分配量估算。其他进程的负载及共享内存会影响这一估计。

## 安全约束

1. Vulkan 句柄封装在 `memory.rs` 和 `queue.rs` 内，所有上下文、队列及缓冲区通过单线程引用计数持有。跨上下文的缓冲区会在记录命令之前被拒绝。
2. `Op::validate` 先检查尺寸乘积、输入数量、类型和长度。后端再检查存储范围、工作组数量和注意力宽度，设备支持时启用 robust buffer access。模型文件不能提供 SPIR-V。
3. 只有设备内存进入可复用池。命令在同一有序队列执行，计算和传输屏障覆盖写后读、写后写和读后写。记录器持有每个缓冲区的强引用直到 fence 完成，防止提前销毁。独立的主机暂存区使用一致映射内存，上传先写再提交，下载等待传输及主机可读屏障完成。
4. 提交或重置失败后停止接受新命令。销毁队列时先等待设备空闲，再释放描述符和管线。缓冲区销毁早于内存归还，分配器销毁早于逻辑设备，最后释放实例和动态库。

## 验证

```powershell
cargo test -p anima-vulkan --release -- --ignored --nocapture
cargo test -p anima-vulkan --release --features cooperative-matrix -- --ignored --nocapture
cargo run --release -p anima-vulkan --example bench -- 0
cargo run --release -p anima-vulkan --features cooperative-matrix --example bench -- 0
```

测试需要真实 GPU。RTX 4080 SUPER 自动启用协作矩阵，Intel UHD 770 使用通用 GPU 路径。测试覆盖不整齐的矩阵边缘、符号扩展、分组旋转、全部 GGML 码位、GQA 与因果掩码、分块注意力的查询和键边界、调制、分块卷积索引、600 次连续上传及内存池清理。微基准先预热并检查结果，循环末尾同步。微基准无法代表端到端生成用时。

Vulkan 通用路径在 RTX 4080 SUPER 上完成了标准版、2.9B、2.9B INT8 ConvRot 三个真实权重及分别开启风格 LoRA 的 512×512 固定噪声逐层比较。六次均通过 [数值验证](numerical-validation.md) 中的判据。

开发过程中，标准版 384×256、8 步、CFG 4、shift 3、种子 1234 的精确模式在 RTX 4080 SUPER 上通过了两条原始噪声轨迹。Euler A / Simple 的八次 latent 均逐值相等，最终 PSNR 57.093 dB、SSIM 0.999673。DPM++ 2M / Normal 的前五次 latent 逐值相等，第八步相对 RMSE 为 0.003304，最终 PSNR 51.043 dB、SSIM 0.999473。两条轨迹的正负文本、适配器输出、首个模型预测均逐值相等。图像仍有 VAE 等阶段的浮点差异。

在 `a006021` 的分组缩放修复后，同一组 DPM++ 2M 的第八步相对 RMSE 降至 0，最终图像 PSNR 为 67.339 dB、SSIM 为 0.999972。标准版 Euler A / Simple 和 DPM++ 2M / Normal 各测四组尺寸、种子与步数组合，覆盖 384×256 的 1234 和 1235 各 8 步、512×512 的 114514 共 8 步和 1234 共 20 步。八组共 88 份潜变量均与参考逐字节相同，最终图像 PSNR 范围为 56.849 至 68.512 dB。

早期协作矩阵内核在 RTX 4080 SUPER（驱动 621.14）上通过短算子测试后，仍会在整图生成中触发 `nvgpucomp64.dll` 编译器工作线程的访问异常。当前内核只处理完整 FP16 分块，避免在该着色器中混入量化解码和不完整分块的写回条件。标准版 512×512、12 步的全层比较和 PNG 回读已通过，PSNR 40.610 dB，SSIM 0.992067。相同规格连续三张的基准运行也已正常完成。变更协作矩阵内核时，应在有参考转储的环境同时复测完整推理与连续生成。

## 512×512 整图对照

提交 `057909a` 包含新的向量化 GEMM 和四行查询注意力。在 RTX 4080 SUPER 上，标准版、2.9B、INT8 ConvRot 的 12 步 Euler 逐层验证通过，最终 PSNR 分别为 38.271、41.551、35.166 dB，SSIM 为 0.987269、0.994062、0.977054。384×256 的 8 步 Euler A 和 DPM++ 2M 同时在通用、优化路径超出参考阈值。此处的三组通过结果不适用于短步数采样器。

采用 [同卡基准](benchmark.md) 的模型与参数，使用同一份 Vulkan 独立程序，先运行通用路径，再运行自动选择路径。每组首张写出 PNG，后两张复用文本条件取平均。迭代速度按 24 步除以两张去噪时间之和计算。热运行样本较少，数据仅适用于当前设备与设置。

第二轮对应 `910836e`，含 CFG 两分支共享前段和 Qwen 文本对齐。该轮自动选择路径的 512×512 标准图为 40.028 dB、SSIM 0.992139，正负文本嵌入在这条轨迹上逐值相等。热去噪吞吐较同程序的通用路径提高到 3.73 倍。这里记录的是两次开发检查点，后续算子变更需独立测量。

| 计量 | 第一轮通用 | 第一轮自动 | 第二轮通用 | 第二轮自动 |
| --- | ---: | ---: | ---: | ---: |
| 启动至首张 PNG，秒 | 16.811 | 9.318 | 16.753 | 8.088 |
| 第二张去噪，秒 | 12.183 | 3.722 | 11.622 | 3.087 |
| 第三张去噪，秒 | 12.301 | 3.784 | 11.684 | 3.168 |
| 热运行去噪，秒 | 12.242 | 3.753 | 11.653 | 3.128 |
| 热运行迭代速度，it/s | 0.980 | 3.198 | 1.030 | 3.837 |
| 热运行整张，秒 | 12.434 | 3.926 | 11.881 | 3.289 |
| 进程峰值工作集，MiB | 5173 | 5175 | 5162 | 5158 |
| 后端跟踪分配峰值，MiB | 6711 | 6711 | 6711 | 6710 |

```powershell
cargo build --release -p anima-cli --no-default-features --features vulkan
./tools/matrix.ps1 -Cases standard,29,8 -Backends vulkan -Out artifacts/coop
$env:ANIMA_VULKAN_PORTABLE = '1'
./tools/benchmark.ps1 -Models "$forge/models" -Cases vulkan -Directory artifacts/portable -Count 3
Remove-Item Env:ANIMA_VULKAN_PORTABLE
./tools/benchmark.ps1 -Models "$forge/models" -Cases vulkan -Directory artifacts/coopbench -Count 3
```

## Intel 集成显卡

Intel UHD Graphics 770（驱动 101.6129）使用通用 Vulkan 独立构建，直接加载 `anima-base-v1.0-Q4_K_S.gguf`（混合 Q4_K 和 Q5_K）、Qwen3 0.6B 和 Qwen Image VAE。256×256、Euler、Uniform、2 步、CFG 4、shift 1、种子 1234 的运行完成了 PNG 输出，跟踪到的分配峰值为 3299.57 MiB。45 份转储均为有限值，PNG 与 RGB 转储逐值相等。与相同提示词和外置 Qwen3 编码器的参考比较，正负提示词的两组 token ID 均完全一致，正负文本嵌入的余弦相似度分别为 0.99999960 和 0.99999995。此项仅验证 Intel 设备运行和文本编码。GGUF 整图的同权重参考差分、AMD 设备以及协作矩阵构建下其余模型的整图数值比较仍需独立验证。
## Auto 文本和大矩阵

`crates/anima-vulkan/tests/probe_text_fp32.py` 在独立的 Forge Python 下用 `-I -B` 执行。M 从 1 到 1024，共八类权重形状。每个形状比较两组独立输入、每组 128 个值，实测 8192 个矩阵形状均可识别。第一轮 88 个形状无法从数据区分偏置是在首段还是末段加入，第二组输入消除了歧义。两次实测保留在 `artifacts/mp/fp32-shapes-qt6rz03c` 和 `artifacts/mp/text-fp32-ranges.csv`。全表单测核对形状、偏置标志、分段长度、并行累加顺序。额外的实卡测试覆盖 21 个极短形状和 7 个非整齐或分段样例。Precise 不调用这些混合文本算子。

满足条件的 NVIDIA 设备启用[128×128 大矩阵分块](performance-optimization.md)，可设置 `ANIMA_VULKAN_GEMM128=0` 独立复测原路径。
## 混合文本的长序列

在 `ANIMA_VULKAN_MATRIX_INFO=1` 下可输出驱动枚举到的矩阵形状、类型、作用域和饱和标志。A31 的长 Qwen 变体占用 20160 字节共享内存。每个子组有 32 个线程，每个线程负责四个键，检查 16 个查询的相对指数。每键按需放大 P 并反向缩放 V，最多借用八个指数位，任一行的新峰值最多上移一位。随后再按四个概率归一到可表示范围。分母始终使用未改动的概率。V 的范围与 QK 分开计算。只对混合文本启用。适配器的长 D64 使用八项缩放。原精确 DiT、VAE 和历史文本路径仍使用原变体。完整实测见[长提示矩阵](mixed-matrix.md)。

## 协作矩阵 MLP 融合

Auto 混合路径的 DiT 第一层使用 128×128 的完整分块。每个子组持有八块 16×16 累加片段，先执行 FP16 乘法与 FP32 累加，再按旧版舍入到 FP16，在 FP32 中计算 GELU 后舍入并存入压缩的半精度输出。这样可省去中间 FP32 张量的整次写回和读回。只有无偏置、没有待加的在线增量且无需分段归约的稠密矩阵可进入。N=8192、K=2048，M 取 512、768、1024、1536 或 2048。

默认只在本机验证的 NVIDIA 10de:2702 启用。设备需支持 32 通道子组、20 KiB 共享内存、FP16 输入配 FP32 与 FP16 两种 16×16×16 协作矩阵片段。设 `ANIMA_VK_FUSED_GELU=0` 可关闭，其他 NVIDIA 设备可显式设为 1 进行实验。两种设置均保留能力检查。Precise 继续使用分离计算。JSON 的 `precision.packed_mlp_kernel` 列出可选内核与适用尺寸。实际命中次数由时间戳记录的 `gelu128` 给出。

A49 的 `gelu128_matches_separate_half_bits` 在五种行数下读取原始 FP16 字，比对 48,234,496 个结果，包括正负零、次正规数和相邻值中点。全部逐位一致。标准提示 DPM++ 2M 及长提示两种求解器与 Forge 显式 FP16 的 165 项全部通过，其中 159 项逐字节相同。另将三组原生输出与 A33 解压版逐文件比对，包括额外跟踪的 30 份中间值，共 195 份均一致。原始数据在 `artifacts/mp/vkgelu49.log`、`vkmix49.log`、`large/vkgelu-a49`。消融实验只向测试进程添加该环境变量，参考、CLI 参数和比较逻辑保持不变。
## 双分支调制投影

A52 使用 `ANIMA_VK_MOD2=1` 试验 M=2、(N,K)=(256,2048) 或 (6144,256) 的无分段混合 GEMM。一个 32 通道子组计算 16 个输出，直接读取权重。两路输入按 16 个通道交错，一次屏障后按原次序做 FP16 乘法和 FP32 累加。最后一个 16×16 读取额外分配并初始化了 28 个 uvec4。16 行存储仅暴露前两行给后续算子。与通用核相比每次写回减少 48 行填充。

独立实卡比位用不同的两行输入和首尾列选择器，12,800 个 FP32 结果全部一致，另检查两种实现的物理分配行数。标准版和 2.9B 各一条、长提示两条显式 FP16 自由采样全部通过。232 个节点与 A50 的对应指标逐行一致，其中 224 项逐字节匹配 Forge，包括全部 48 步 latent。原始记录为 `artifacts/mp/vkmod2-unit-a52.log`、`artifacts/mp/large/vkmod2-a52`。
A55 在通过能力检查的 RTX 4080 SUPER 上默认启用双行调制。其他 NVIDIA 设备可用 `ANIMA_VK_MOD2=1` 显式试验，`0` 禁用，Precise 不进入该实现。两轮实测和遥测范围见[设备计时](performance-optimization.md)。
## A54 混合精度投影舍入

用 `ANIMA_VK_ROUND_GEMM=1` 让协作矩阵 128×128 shader 在完成 FP32 累加后对寄存器里的结果逐个调用同一 half_round，再按 FP32 写回。只允许形状 2048³、无偏置、无待加增量、稠密混合 DiT 的注意力投影。普通投影、未命中形状、不支持该特性的设备和 Precise 保留原路径。开启后日志和 JSON 报告能力，实际调用次数以时间戳为准。

实卡 `round128_matches_separate_fp32_bits` 覆盖舍入中点、正负零、次正规数、溢出边界和密集归约，4,194,304 个 FP32 结果与两次 dispatch 逐位一致。日志在 `artifacts/mp/vkround-unit-a54.log`。独立自由采样 `artifacts/mp/large/vkround-a54` 覆盖标准和 2.9B DPM++ 2M 及长提示两种求解器。232 项达标，224 项和全部 48 步 latent 逐字节相同，232 项误差与 A50 一致。详见[整图性能](performance-optimization.md)。
A57 同时启用双行调制和 round128，在 `artifacts/mp/large/vkround-a57` 逐一确认四份 CLI 报告包含两个内核。232 项达标、224 项逐字节一致，48 步 latent 全部逐字节一致。整份指标 CSV 与单独启用 round128 的 A54 相同，各行也与 A50 对应样例一致。
A58 起仅在 RTX 4080 SUPER（10de:2702）的混合投影上默认启用 round128。可用 `ANIMA_VK_ROUND_GEMM=0` 保留独立舍入。其他具备相同协作矩阵能力的 NVIDIA 设备仍需显式选择。两轮配对数据见[性能记录](performance-optimization.md)。
## A60 旧版长提示的分项复验

仅在显式 `--vulkan-fast` 下读取 `ANIMA_VK_LEGACY_ALIGN`。这是对旧版 FP32 激活路径的差分诊断，Auto、`--precision fast`、Precise 都不读取。用逗号选择 `text-gemm`（文本分段）、`qwen`（因果长序列）、`adapter`（长 64 维补偿注意力）、`dit`（DiT 分段）、`square` 或 `rect`（128 维的 Q、K 序列长度相同或不同）。`text` 代表前三项，`all` 开启六项，缺省和 `0` 均关闭。需要相应协作矩阵、子组和共享内存能力。JSON 的 `legacy_alignment` 记录实际开关，实验值不可用于声称旧路径原有的速度。

在 512×384、种子 9876、Shift 3、12 步、Qwen 687 和 T5 781 词元的原始长提示上跑了[12 种配置、24 条完整轨迹](benchmark/legacy-long-a60.csv)。原始数据 `artifacts/mp/large/legacy-v60-test-0` 至 `-11`。每次执行 `tools/solver_matrix.py --references artifacts/round2/more --original artifacts --devices vulkan --long-prompt --vulkan-fast`，指定独立 `--out` 和 v60 `--exe`。所有失败都保留。

缺省时第一处偏差为正向 text，DPM++ 2M 末步相对 RMSE 0.034469。仅 `text` 时首次偏差移至 RoPE，DPM++ 2M 达标但 Euler A 未达标。再加 `dit` 时首次偏差是 attention，DPM++ 2M 末步相对 RMSE 0.052357。再单独加 `square` 时首差为 block0。只有六项全开在这批测试中同时通过两个求解器，24 步 latent 全部逐字节一致，其代价包含完整补偿注意力，不能算作快速解法。未将它设为旧版吞吐路径默认值。正式复现高精度时仍使用 Precise。显式 FP16 对应独立 Forge 参考的两条长提示在新 Vulkan 混合路径上均已达标。

## A70 大矩阵融合试验

独立工作树 `experiment/a70-vk-large` 在 `884a60a` 试验 M=2304、4096、4608、8192 的 round128 与 gelu128，限支持协作矩阵及对应写回的 10de:2702。此实验未打入 A69。单独的实卡测试检查四种 M 下 39,321,600 个 FP32 舍入结果及 157,286,400 个 FP16 GELU 结果，全部逐位相同。日志 `artifacts/mp/vkepilogues-a70b.log`。

首轮设置在外层的实验变量被隔离，`artifacts/mp/nvme/highres-a70-vk` 是实际关闭时的基线。现在需指定 `tools/mixed_matrix.py --devices vulkan --vk-large-epilogues`，并同时核对工作进程开关、设备启用日志与返回的实际调度。普通验证仍隔离外层 `ANIMA_` 变量。A70b 两条标准版 CFG 4、DPM++ 2M Normal、12 步轨迹分别在 768²、1024² 启用 M=4608、8192，每图 2016 次融合舍入和 336 次融合 GELU。与 Forge 显式 FP16 的 110 项均达标，106 项全等，24 步 latent 全等。与未启用版本比较，两组 130 份实际 trace 文件共 2,012,562,016 字节全部相同。保留 `artifacts/mp/nvme/highres-a70b-vk` 和 `vk-a70b-traces.json`。仅凭固定输入和两张诊断图无法确定吞吐收益。

## A70 大图投影融合

[大图配对报告](vulkan-epilogues.md)记录 10de:2702 上的开发实验。分别在同一 Vulkan-only 程序关闭与开启融合。768² 和 1024² 的 130 对原生跟踪文件相同，110 个节点通过显式 FP16 的 Forge 参考。A70b 程序在隔离分支，不属于 A69 包。1024² 的未融合连续组在首图内变慢，需用反向顺序和时间戳复查。

### 大图投影融合与计数

A79 将 [A70c 实验](vulkan-epilogues.md)接入主线。仅在进程启动前设置 `ANIMA_VK_LARGE_EPILOGUES=1` 才允许 RTX 4080 SUPER（10de:2702）在 768² 或 1024² 的稠密 FP16 混合 DiT 中使用额外的投影舍入与 GELU 融合。Precise、量化、非目标几何或设备保持原选择。每张图请查 `Engine::precision_report()` 和 CLI 生成后 JSON 的 `vulkan_large_epilogue_dispatches`。准备阶段只标注资格，失败或取消图像不发布部分计数。公开的 `Plan` 结构不变。
