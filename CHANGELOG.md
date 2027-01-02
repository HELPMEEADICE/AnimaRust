# 更新记录

## 0.1.0-dev

- [A100](docs/cuda-a100.md) 沿用显式开关 `experimental-sage-memory`，增加 Wan 空间注意力 QKV 原位重排和稠密 Sage 请求缓冲提前释放。默认构建不变。

- 合入可选 [A97](docs/sage-text-memory.md)。CUDA Sage 可紧凑存放文本权重，在设备上准备双路条件，复用投影计划并优化 Wan 解码。附带换词和缓存命中配对测试。

- 新增 `check_sage --bench-vae` 与 `tools/sage_vae_pair.py`，固定独立 Forge 的末步 latent，分别记录冷、预热、热解码，复核每次浮点输出和保存的 PNG。

- 新增 Linux x86_64、AArch64 三种后端组合的交叉链接与 ELF 复核。保留 fp16-flow.json 的历史字节哈希，避免新工作树自动转换换行。

### 混合精度开发版

- 修复 Precise Euler Uniform 第 4 步起的舍入偏差。保留混合精度的原始 arange 网格，新增 12、20、28 步的位型测试。

- 增加显式 SM89 ConvRot256 原生 W8A8 整网推理、双分支固定输入诊断及独立配对基准。保留原默认与精确路径。

- CUDA SageAttention 省去完整覆盖缓冲区的清零，居中 K 仅在算子检查时生成。23 条轨迹共 1481 个节点全等。独立包检查的驱动缓存限制在验收输出目录。

- 加载 INT8 时拒绝冲突的缩放字段与错误类型的 ConvRot 描述。真实 40 块的 640 份矩阵均通过元数据复核。
- 发布回归清单拒绝嵌套多余张量、链接和不可读取的目录。新增 CUDA 相同 Lt 计划的配对测试和 Vulkan 反向基准的 A55 归档核对。两种大图的 32 对 Vulkan RGB 全等，详见[反向复验](docs/vulkan-epilogues.md)。

- A71 对 SM89 Sage 的三个大图键长改用八通道向量化 V。四组独立 Forge 参考 220 项逐字节一致。保留标量实现与任意尾部支持。[设备计时](docs/performance-optimization.md)与正式冷热比较分开记录。此项在 A69 打包之后。

- [A69 开发包](docs/release-a69.md)通过 8 次隔离出图和 65 条自由采样的 3823 项对照。新增离线发行回归清单，按相对路径、文件长度和 SHA256 比对评分及额外跟踪文件。

- CUDA SM89 的 28 层标准版在四种较大尺寸可自动选择 Sage。修正 96² 通道顺序、矩形残差两种通道顺序的边缘行和 4096 行矩阵尾块。四组 DPM++ 2M Normal 逐字节匹配 220 项。
- 新增 Windows 三种后端与源码统一打包、历史归档复核、逐卷积归约探针。A62 双端包 512² 三组冷热实测共 48 对 RGB 和随机流逐字节一致，记录了显存差异与慢样本。

- CUDA SM89 显式 Sage 支持四种更大尺寸。按真实宽高更新 RoPE，支持含补齐行的注意力转置，VAE 处理非整分块。标准版完成 220 项自由采样验证。

- [A62](docs/release-a62.md) 开发包包含标准版、2.9B 的 SM89 自动选择和离线 DiT LoRA。增加 40 层的解压后实卡校验。双端程序通过 61 组、3603 项回归。

- 修复混合文本和 DiT 适配器切换时的重叠上传，以及离线秩 8 合并的 FP32 分段归约。CUDA 和 Vulkan 在 476 个目标的真实文件上通过两组共 110 项验收。
- 默认 Vulkan 在 10de:2702 的稠密混合 2048³ 投影上融合末端 FP16 舍入。CUDA 和 Forge 基准增加按请求配对、逐图 RGB 校验和实际缓存命中记录。

- CUDA SM89 的 BF16 Sage 支持在标准版及 2.9B 上离线合并 DiT 投影 LoRA。CLI 报告有序适配器、强度、合并方式和生效矩阵数。四组单、双 LoRA 的 244 个节点逐字节一致，见[合并测量](docs/forge-precision.md)。
- 显式 FP16 在 CUDA、Vulkan 上新增四种大分辨率自由采样验证。Vulkan 对实测 RTX 4080 SUPER 默认使用双行调制，投影舍入有独立开关。CUDA DiT 和 Wan 共用一份同流 Lt 工作区。

- Sage 的 DiT 与 Wan 解码器在同一流上共享 cuBLASLt 工作区。五组自由采样逐字节一致，引擎常驻分配减少 32 MiB，未测得稳定提速。

- RTX 4080 SUPER Vulkan 为双分支时间调制使用独立的两行投影内核。两轮交错测试各 40 张热图，开启后中位耗时减少 19.58 ms。

- SM89 默认 Auto 可选择 40 层 BF16 Sage。预览版和 Silvermoon 的 6 组独立自由采样共 450 项逐字节一致。

- 显式 Sage 和固定输入诊断支持 40 层 2.9B 稠密 BF16 模型。按权重目录逐层核对形状，按实际层数分配交叉注意力缓存并记录 `dit_blocks`。预览版和 Silvermoon 的 DPM++ 2M 两组 134 项逐字节一致。

- 绑定同一请求的分步文本编码和解码精度，新增 `Engine::clear_prepared_precision()`。Sage 共享已校验的模型和 VAE 映射，独立 VAE 基准在解码后读取实际策略。

- RTX 4080 SUPER 的 Vulkan 混合路径融合稠密 MLP 投影与 GELU，保留两次半精度舍入。五种矩阵尺寸通过原始 FP16 比位，对照见 [Vulkan](docs/vulkan.md)。

- SM89 Sage 复用激活、调制与残差缓冲，按需写出归一化跟踪值。[四轮实测](docs/performance-optimization.md)显示 512² 的两对热运行中位数各缩短 25.43 和 30.66 ms。

- Auto 对符合条件的 SM89 标准版请求自动选用 BF16/Sage，跨步保留量化 K/V，支持下一次请求重新决策。保留 `--attention fp16` 与独立 Precise 路径。9 组独立采样的 567 个节点逐字节一致。
- Wan 新增隐式首卷积、分组重排、逐块 SDPA、RGB 输出卷积和四组通道归约。修正 BF16 split-K 与中间舍入，固定 latent 的 117 项解码检查全部一致。详见 [VAE 报告](docs/sage-vae.md)。

- 新增 `--attention sage` 实验性 SM89 BF16 整网，保留已有 Auto、Precise 和 Fast。源文本权重直接转 FP32，合并自注意力 QKV，使用原生 INT8 QK、FP8 PV 和 BF16 Wan 解码。修正 1024 行 K 均值归约和全零 V 通道的非有限值。新增默认 Forge BF16 基准校验和双分支逐块诊断。

- A33 解压包完成 4 次 Precise 出图和 20 组 Auto 双端回归。扩展 SM89 Sage 探针至单分支及非整齐长度，修复 1008 行的 K 均值舍入。

- 在 SM89 上用稳定 Rust 生成 PTX，首块探针对齐 SageAttention2 的 INT8 QK、E4M3 PV、在线 softmax 和 BF16 输出。独立计量量化与融合阶段。新增默认关闭的 cuBLASLt 计划复用实验。

- 对齐 Forge 长 Qwen 的因果分组注意力和适配器长序列归约，修正 Vulkan 极小概率与 DiT 末层投影。两种后端通过 Shift 3 长文本两组独立回归。
- 修复 CPU 正态随机序列的有符号零，新增逐位回归。新增全层文本注意力回放和可选 Vulkan 矩阵能力日志。

- 新增默认 Auto、精确 Precise、可选 Fast、组件覆盖和每图精度报告。保留两个旧 Vulkan 开关，历史回归命令显式指定精确模式。
- 新增两端分块半精度注意力、独立批次 CFG、打包 GELU 及卷积展开。修正混合模式的调制、旋转和像素舍入次序。
- 对齐混合文本的分段矩阵、DiT 的 MLP 投影和离线 LoRA 合并，修正 VAE 卷积与偏置舍入，融合双端半精度加法。
- 验证 8192 个文本矩阵形状和非整齐尾块，符合条件的 NVIDIA Vulkan 设备启用 128×128 GEMM。离线合并可保留 BF16 LoRA 低幅值。
- 在 SM89 混合 MLP 的已测形状上直接写回 FP16 并原地执行 GELU，修复设备计时漏记 cuBLASLt 命令。
- 新增 Forge 真机追踪、自由采样矩阵、固定 latent 解码、冷热进程基准和按 GPU 时钟统计的性能工具。已知超限及未对齐路径见[逐层矩阵](docs/mixed-matrix.md)。

- 固定长度分块改用数组切片，修复 Rust 1.101 下 Windows 和 Linux CI 的 Clippy 报错。
- 采用 AGPL-3.0-only，Windows 打包脚本随包附带 LICENSE。

### 数值和性能复验

- CUDA 与 Vulkan 精确模式增加 33 至 1024 词元的因果注意力，修正 Vulkan 适配器分块和文本矩阵分段。新增长提示自由采样回归，保留快速模式失败记录。

- 修正 CPU 连续正态噪声、Normal 网格与 Euler A 更新次序。DPM++ 2M 的对数时间系数由所选设备一次计算。失败用例和旧阈值均保留。
- 增加 Qwen 短序列 GQA、设备旋转表、按算子匹配的 RMS 和调制，以及 DiT 自注意力的归一化旋转融合。
- CUDA SM80 起使用分块补偿注意力，跳过经 GPU 证实的 K/V 零尾部乘法，保留完整 softmax 归一化。打包时嵌入 PTX，减少运行环境依赖。
- Vulkan 支持协作矩阵和分块注意力。Euler A 和 DPM++ 2M 按硬件能力优先启用分组缩放的精确路径。用 `--vulkan-precise` 强制要求该能力，或用 `--vulkan-fast` 选快速路径。
- 新增 22 组权重复验、独立 GGUF 加 LoRA、Qwen 文本 LoRA、固定速度回放和两个完整 WebUI 参考基准。
- 共享 CFG 时间调制和首层自注意力。评估独立 CUDA Graph 静态投影，保留完整网络的动态执行路径。

### 已实现

- 以 Cargo workspace 提供 Rust 库、CUDA / Vulkan 双后端和独立 CLI，支持正负提示、权重、长提示、批量、取消、进度和 PNG 元数据。
- 原生 mmap 读取标准 Anima、2.9B、社区微调、INT8 ConvRot、缩放 FP8、GGUF 与整合权重。嵌入 Qwen 与 T5 词元化数据。
- 实现 Qwen3 0.6B、Anima 适配器、Cosmos 主干、CFG、四种 flow 积分器、两种噪声源和分块 Wan 单帧解码器。
- 同时启用多份 LoRA，可热切换、卸载、运行时低秩计算或浮点非破坏性合并。
- 提供 CUDA 在线及分片注意力、固定页上传、GPU BF16 转换和量化矩阵路径。Vulkan 使用离线着色器、设备池、子组归约与可选协作矩阵。
- 原生逐层验证与独立 Forge 部件参考。包含标准和 2.9B 固定配置复验、FP8 和 GGUF 同权重逐层验证、1024² 实图与低显存切换测试。

### 修复与限制

- 恢复固定页内存复用所需的同步事件。Intel 在 384 维注意力使用共享内存归约。实验 Vulkan 协作矩阵限定于完整 FP16 分块。
- 采样器差异、未验收格式和平台见 [兼容矩阵](docs/compatibility.md) 与 [路线](ROADMAP.md)。

- Vulkan 增加 768²、1024² FP16 投影舍入和 GELU 融合的显式实验开关，逐图记录实际调度。A70c 两条自由轨迹 110 项达标，1024² 关闭组的计时异常仍单列。见[实验边界](docs/vulkan-epilogues.md)。
