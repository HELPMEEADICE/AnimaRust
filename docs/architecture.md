# AnimaRust 架构

## 每个引擎的精度策略

`Engine::open` 使用默认 `PrecisionPolicy`。`open_with_precision` 根据组件选项、量化状态与后端能力解析 [Plan](../crates/anima-model/src/precision.rs)。一个引擎持有一套不可外部修改的执行计划，切换计划或设备需新建引擎。模型映射、LoRA 合并副本和提示缓存都不会跨引擎共享。`--attention auto` 在缺少 FP16 注意力支持时使用后端原有注意力，并在 JSON 中报告实际路径。显式 `--attention sage` 选择实验性 SM89 BF16 管线，条件不满足时返回错误。

Auto 的 FP16 配置中，Qwen 和 adapter 的普通矩阵用 FP32 激活，存储权重按 Forge 的加载规则转为半精度后扩到 FP32。DiT 权重与投影输入采用 FP16，FP32 累加，投影结果在指定边界舍入。残差与采样状态保留 FP32。MLP 的首个投影与 GELU 舍入后直接打包，卷积按单帧因果核分块展开为半精度。跨算子的普通缓冲仍以 FP32 为主，详见[实测对照](forge-precision.md)。

CUDA 文本带偏置投影采用严格 FP32 的 cuBLASLt 与 1 MiB 工作空间。打包的 DiT 第二次 MLP 投影在 M≥768、N=2048、K=8192 时使用零工作空间的 cuBLASLt，避免切分 K 改变舍入。其余常规半精度投影使用 GemmEx。

混合文本的 `TextAttention` 与原有注意力使用同一套尺寸、因果和分组检查。Qwen 的 16 个查询头直接读取 8 个键值头，长序列按 16 行查询与 128 列键分块。每行的未来键同时从最大值和分母中排除。短文本、精确回归和不支持补偿乘积的硬件保留各自原有路径。DiT 的补零条件仍参与 softmax。

常规 FP16 混合注意力支持正负两个独立批次。High、像素数不超过 1024²、条件等长且不超过 1024 行时可合批。每个分支独立计算 softmax，只共享相同的时间调制。每次生成局部缓存交叉注意力的 K/V，按请求释放，下一张图重新建立。串行路径共享第一个自注意力结果。混合采样先由正负速度分别求去噪预测，再合并 CFG。Precise 维持历史运算顺序。

所有 crate 从工作区继承 [AGPL-3.0-only](../LICENSE)。内置词表的许可见[第三方组件](../THIRD_PARTY.md)。

## 从权重到 PNG

CLI 持有一个 `Engine<B: Backend>`。应用也可以直接使用 `anima-model`。设备、映射文件、LoRA 和条件缓存与引擎同寿命。设备句柄限定在创建它们的线程，GUI 可以用独立工作线程持有引擎，跨线程发送请求、进度及取消标志。回调在第 0 步和每个完整采样步后触发，返回 false 会终止后续执行。批量 CLI 顺序复用引擎并递增 seed。

| 模块 | 职责 |
| --- | --- |
| anima-loader | 只读 mmap、规范名称、张量目录、按行抽取词嵌入、低秩映射、量化描述与解码 |
| anima-tensor | 检查逻辑形状和元素数，设备命令、缓冲与可选 SagePipeline 接口。矩阵按行连续存储 |
| anima-cuda | cudarc 动态装载驱动、cuBLAS 和 cuBLASLt，支持构建期或运行期 NVRTC。独立流、固定页暂存、流序分配和释放 |
| anima-vulkan | ash 设备、描述符、命令缓冲、存储池及离线编译的 SPIR-V |
| anima-model | 词元、Qwen3、适配器、DiT、单帧 VAE、条件与权重缓存、矩阵形状及动态 LoRA |
| anima-sampler | MT19937、Philox、flow 时间网格、确定性及随机积分 |
| anima-cli | 设备选择、检查、生成、批处理、原生差分和基准 |

### 文本条件

Forge 入口为 `backend/diffusion_engine/anima.py`。注册到 `huggingface_guess.model_list.Anima`，文本预处理在 `backend/text_processing/anima_engine.py` 与 `_comfy.py`。两套词表直接嵌入程序。按括号片段分别编码，Qwen 空提示用 151643，T5 整句追加一个 1。Qwen 基座含 28 层、1024 宽、16 个 Q 头、8 个 KV 头、每头 128 维，使用 10⁶ 底数的 split-half RoPE、因果 GQA、SwiGLU、末层 RMSNorm。语言适配器以 T5 词嵌入为查询，在每层执行双向自注意力、到 Qwen 的交叉注意力和 GELU MLP。每头 64 维、16 头、RoPE 底数 10⁴。仅在适配器输出乘 T5 权重。短提示补零到 512，长提示保留原长，当前保护上限为 32768 个词元。

### 流模型

从 `backend/nn/anima.py` 及本机张量头联合确定。潜空间为 [16,H/8,W/8]。每个输入 patch 将补零 mask 与 16 个通道按 c,h,w 排列为 68 元素。输出则将 64 元素按 h,w,c 展开。主干包含 28 或 40 个 2048 宽的块，MLP 宽 8192。单帧 3D RoPE 的 128 个通道按时间、高、宽切为 44、42、42，空间外推系数为 4。频率计算按 Forge 的 FP16 舍入位置处理，使用 FP32 乘位置及三角函数。

网络接收 flow σ。正弦时间嵌入经 RMSNorm 与每支低秩投影得到调制项，另一路共享投影产生全局偏移。每块包含自注意力、交叉注意力、GELU MLP。归一化、平移、缩放、门控残差均在 GPU 执行。模型预测速度 v，速度形式的 CFG 为 v₋ + cfg × (v₊ − v₋)，Euler 更新为 x + (σ' − σ) × v。其他积分器见 [采样验证](samplers.md)。条件缓存保留最近两条提示。常规 DiT 在高显存模式下为每张图缓存两条 CFG 分支的交叉注意力 K/V，超过 1024 行时关闭此缓存。切换 LoRA 清空文本条件，K/V 不跨请求共享。

### 单帧 VAE

`backend/nn/wan_vae.py` 与 `modules_forge/packages/huggingface_guess/latent.py` 给出解码路径。按通道还原 z × std + mean，执行 post-quant、初始卷积、残差与 384 维空间注意力、四组残差与三次 2 倍上采样，最后归一化、SiLU、RGB 卷积。单帧因果卷积只访问最后时间片。GPU 以 NHWC 布局进行分块 im2col，分块保留完整邻域。输出范围裁剪至 [−1,1] 后线性映射至 0..255，混合 VAE 直接截断，精确 VAE 按 nearest-even 舍入到 8 位。当前公开管线只做文生图与解码。

## 计算与存储

Precise 使用 FP16 乘数、FP32 累加和残差，注意力 softmax、归一化和调制使用 FP32。BF16、FP32 文件进入 GEMM 时会转 FP16。在 Precise 下，CUDA SM80 起的 64/128 维非因果同头数注意力使用[三项补偿乘积](sdpa.md)和分块在线归一化。Turing 和 VAE 长序列使用 cuBLAS 分片 QK/AV，分数暂存上限 64 MiB。短序列、因果、GQA 使用逐 warp 在线 softmax，可通过 `ANIMA_ONLINE_ATTENTION=1` 强制在线路径。Vulkan 使用独立计算着色器，详见 [设备说明](vulkan.md)。INT8 / FP8 / GGML 量化存储与 LoRA 的适用策略见 [权重说明](weights.md)。

主机负责文件解析、词元化、时间与旋转系数、布局变换、采样积分、CFG、PNG 和可选的一次性 LoRA 合并。正式网络的线性投影、注意力、激活、卷积和归一化由所选 GPU 计算。CPU Offload 仅将部分权重保存在主存。GPU 分配或执行失败会返回错误。[CUDA Graph 实验](cuda.md)已验证静态投影重放。完整去噪尚涉及动态分配、分支和设备读回。

## 安全边界

- 保持 mmap 文件只读且长度不变。拒绝重名、非法数据范围和不兼容量化布局。
- 指令校验覆盖元素数、类型、行跨度、输出长度与索引乘法。设备缓冲由创建引擎独占。CUDA 主机事件必须开启，防止 DMA 未完成时复写固定页缓冲。
- Vulkan 存储、描述符与命令引用由 fence 管理。释放用户句柄不会提前释放未提交命令所需的内存。设备池可用 `Engine::trim` 清空。
- Auto 离线合并先从原始 LoRA 因子计算 FP32 增量，每个适配器独立缩放、舍入到 FP16 并更新 FP16 临时副本。混合文本层再将合并权重扩展到 FP32。新适配器集构造成功后整体替换。合并从只读文件生成独立权重。失败不会累积更改。标签路径限定在指定 LoRA 根目录内。

## 显式 SM89 BF16 管线

`--backend cuda --precision auto --attention sage --memory high` 对应 `PrecisionPolicy { attention: Attention::Sage, ..Default::default() }` 和 `Memory::High`。引擎及三个组件都要求 Auto。使用 `--memory auto` 时，最终解析结果也必须为 High。当前仅 CUDA 计算能力 8.9 启用该能力，常规 Auto 不会因检测到 SM89 自动切换。Precise、Fast、Vulkan 及其他 CUDA 架构保留各自路径。

[Engine](../crates/anima-model/src/lib.rs) 要求标准 28 块 BF16 主干、BF16 VAE、未量化组件，拒绝非空 LoRA 列表。图像固定为 512×512，正负条件各为 512×1024，包含有效的补零行。生成必须同时执行两个 CFG 分支，要求 CFG 不等于 1，不能设置 `--serial-cfg`。这些限制适用于完整管线。独立注意力探针另测的非整齐长度、单分支形状不能用来判断整图支持范围。

### 数据流和资源

1. [SagePipeline](../crates/anima-tensor/src/lib.rs) 由 CUDA 后端为每个引擎创建。Qwen 和适配器继续使用共享文本网络，稠密权重从原始类型直接扩到 FP32。每张图都调用 `prepare`，先清除旧条件和步号，再将 FP32 条件按先负后正转成 BF16，上传到引擎自己的流。命中文本缓存时也会准备当前图片的条件。
2. [BF16 主干](../crates/anima-cuda/src/sage/block.rs) 每步接收 FP32 latent 与时间，按 BF16 边界打包并构建双分支 patch。投影使用 [cuBLASLt](sage-lt.md) 的 BF16 输入输出和 FP32 计算类型。自注意力将 Q、K、V 权重按输出通道拼接后按块缓存，交叉注意力在每步重新投影。两路注意力均为 16 头、头宽 128，Q 长 1024，K 分别长 1024 和 512。层归一化用 FP32 归约，调制和门控残差写回 BF16。
3. [Sage 内核](../crates/anima-cuda/src/sage/mod.rs) 由 Rust 生成 PTX 8.7，交由 CUDA 驱动加载。按 HND 排列的 BF16 输入经 K 中心化和逐线程量化，QK 用 INT8 乘法和 INT32 累加。在线 softmax 用 FP32 分母，PV 使用 E4M3 乘数、FP16 分块累加和 FP32 运行和，最终写 BF16。每步完成后将两路预测转成 FP32，以正、负顺序交还模型层。采样器按分支计算 `x − σv`，再用 FP32 合并 CFG。
4. [Wan 解码器](../crates/anima-cuda/src/sage/vae.rs) 将单帧因果卷积核最后一片打包并缓存在设备，偏置和 gamma 同属该解码器。3×3 卷积分块展开邻域，1×1 直接投影，最近邻上采样在读取邻域时完成。空间注意力使用 384 通道的 BF16 Q/K/V 和 FP32 在线统计，独立于 DiT 的 INT8/FP8 注意力。卷积、偏置、残差存在各自的 BF16 舍入边界。

DiT 与 VAE 各持有一份 32 MiB cuBLASLt 工作区。当前 `resident_bytes` 计入这两份工作区、设备权重缓存、旋转表和当前条件。激活和解码结果随调用释放。`Engine::memory` 将这部分常驻量加到后端跟踪的当前值和历史峰值上，未覆盖 Sage 每次调用的所有临时分配。驱动占用和进程峰值需要另行采样。

### 构建和证据范围

[构建脚本](../crates/anima-cuda/build.rs) 在 `ANIMA_EMBED_PTX=1` 时使用构建机 NVRTC 生成通用 compute_75、compute_80 PTX，以及 compute_89 的 DiT 和 VAE 辅助内核。未嵌入时，开发构建在运行期间用 NVRTC 编译辅助内核。Sage 的 Q/K 量化、V 打包和注意力 PTX 由 Rust 直接生成。Vulkan-only 构建不需要这些模块。

当前 [check_sage 示例](../crates/anima-cuda/examples/check_sage/main.rs) 的 `--sample` 和 `--vae` 通过 Engine 调用显式 Sage 管线。固定输入模式由库内的诊断入口处理。历史提交 `ebf553a` 的[自由采样验证](sage-validation.md)记录了三种 12 步采样的节点结果、早期失败和第 3 步 K 均值修复，VAE 与 RGB 尚有差异。该探针数据仅对应当时的实现。当前 CLI 和独立发行包需要各自的数值、性能及依赖复验。

## 上游核对

[Anima 官方说明](https://huggingface.co/circlestone-labs/Anima)用于核对模型生态和组件。[Forge Classic](https://github.com/Haoming02/sd-webui-forge-classic) 的本机版本及真实文件头决定这里的计算细节。[ComfyUI Predict2](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/cosmos/predict2.py) 与 [Diffusers Cosmos](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_cosmos.py) 用于核对主干结构。[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)、[GGML Vulkan](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan)、[Candle](https://github.com/huggingface/candle) 和 [FlashAttention](https://github.com/Dao-AILab/flash-attention) 用于比较独立后端、量化存储与注意力实现路线。

