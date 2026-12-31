# Vulkan Compute 后端

## 构建与运行

在项目根目录执行下列命令。编译机需要 Rust 和 C++17 编译器。Cargo 的构建脚本使用 glslang 离线编译 GLSL，生成的 SPIR-V 直接嵌入二进制。运行时通过 ash 加载系统 Vulkan 驱动。Vulkan 独立构建无需 CUDA Toolkit、Vulkan SDK 或外置着色器文件。

```powershell
cargo build --release -p anima-cli --no-default-features --features vulkan
./target/release/anima-cli.exe devices
```

生成时指定 `--backend vulkan --device 0`。设备列表优先列出独立 GPU，过滤 Vulkan CPU 实现。要求 Vulkan 1.1、计算队列、每工作组至少 256 个调用，且 X 维支持 256 个调用。单个缓冲区受设备的 `maxStorageBufferRange` 限制。设备不满足要求时会报错。

## 计算路径

- 模型、激活和权重进入相同的 `Backend` 接口。FP32 激活仅在进入矩阵乘法时舍入为 FP16，累加和残差使用 FP32。通用 GEMM 的工作组为 16×16，每个线程计算 4×4 输出，步进为 16 个输入通道。两个操作数打包后写入共享内存，保证着色器编译器无法直接消去半精度舍入。
- INT8 ConvRot 按 256 个特征分组，在共享内存执行四级 Hadamard 旋转。GEMM 直接读取带符号字节和逐行缩放系数。Q8_0、Q4_K、Q5_K、Q6_K 也在 GEMM 分块读取时解包，量化矩阵常驻数据保持紧凑。布局依据 GGML 的 [块定义](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) 和 [参考解码](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c)。
- 注意力通过在线 softmax 累加，避免生成完整的序列长度平方矩阵。32 通道子组支持算术归约时，按 64、128、384 三种 head dimension 编译专用内核。相邻子组计算同一个头的相邻查询，复用 K/V 缓存。其他宽度使用工作组共享内存归约，最大支持 384。Intel UHD 770 在驱动 101.6129 上执行 384 维专用内核时出现部分输出缺失，因此 Intel GPU 在该维度上使用通用归约。
- 通过 `--features vulkan,anima-vulkan/cooperative-matrix` 可以在独立 CLI 构建中启用实验性 [VK_KHR_cooperative_matrix](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html)。运行时检查 FP16 算术、Vulkan 内存模型、32 通道子组和设备枚举的 16×16×16 FP16 乘数、FP32 累加矩阵。只对 M、N 均为 64 的倍数且 K 为 16 的倍数的 FP16 GEMM 启用。量化权重、其他形状及不支持的设备继续走通用 GPU 内核。该功能默认关闭。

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

测试需要真实 GPU。两种构建都在 RTX 4080 SUPER 和 Intel UHD 770 上完成了算子差分。RTX 在实验构建中启用了协作矩阵，Intel 使用通用 GPU 路径。测试覆盖不整齐的矩阵边缘、符号扩展、分组旋转、全部 GGML 码位、GQA 与因果掩码、调制、分块卷积索引、600 次连续上传及内存池清理。微基准先预热并检查结果，循环末尾同步。微基准无法代表端到端生成用时。

默认 Vulkan 构建在 RTX 4080 SUPER 上完成了标准版、2.9B、2.9B INT8 ConvRot 三个真实权重及分别开启风格 LoRA 的 512×512 固定噪声逐层比较。六次均通过 [数值验证](numerical-validation.md) 中的判据。

早期协作矩阵内核在 RTX 4080 SUPER（驱动 621.14）上通过短算子测试后，仍会在整图生成中触发 `nvgpucomp64.dll` 编译器工作线程的访问异常。当前内核只处理完整 FP16 分块，避免在该着色器中混入量化解码和不完整分块的写回条件。标准版 512×512、12 步的全层比较和 PNG 回读已通过，PSNR 40.610 dB，SSIM 0.992067。相同规格连续三张的基准运行也已正常完成。变更协作矩阵内核时，应在有参考转储的环境同时复测完整推理与连续生成。

```powershell
cargo build --release -p anima-cli --no-default-features --features vulkan,anima-vulkan/cooperative-matrix
./tools/matrix.ps1 -Cases standard -Backends vulkan -Out artifacts/coop
./tools/benchmark.ps1 -Models "$forge/models" -Cases vulkan -Directory artifacts/coopbench -Count 3
```

Intel UHD Graphics 770（驱动 101.6129）使用通用 Vulkan 独立构建，直接加载 `anima-base-v1.0-Q4_K_S.gguf`（混合 Q4_K 和 Q5_K）、Qwen3 0.6B 和 Qwen Image VAE。256×256、Euler、Uniform、2 步、CFG 4、shift 1、种子 1234 的运行完成了 PNG 输出，跟踪到的分配峰值为 3299.57 MiB。45 份转储均为有限值，PNG 与 RGB 转储逐值相等。与相同提示词和外置 Qwen3 编码器的参考比较，正负提示词的两组 token ID 均完全一致，正负文本嵌入的余弦相似度分别为 0.99999960 和 0.99999995。此项仅验证 Intel 设备运行和文本编码。GGUF 整图的同权重参考差分、AMD 设备以及协作矩阵构建下其余模型的整图数值比较仍需独立验证。
