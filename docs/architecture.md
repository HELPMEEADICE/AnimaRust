# AnimaRust 架构

[A97](sage-text-memory.md) 的 `SagePipeline<Buffer>` 允许同流绑定两路 FP32 条件，按负、正顺序舍入为 BF16。设备不支持时退回主机传递，转换失败直接报错。文本 BF16 源矩阵在使用前按位展开，DiT 与解码器各自持有 Lt 计划。

[A86](convrot-block.md) 复用 Sage 的注意力、KV 缓存与解码。40 个块的 640 个投影保留 INT8 权重和各自比例，输入以 256 通道为组旋转，逐行量化。两行调制走 dp4a，大矩阵走 cuBLASLt INT32。量化路径拒绝 LoRA 与非 512² 请求。

SM89 的 Sage Q/K/V 与输出在首轮完整覆盖各自的有效区和内核会读取的填充区。缓存仅在首轮成功后发布。居中 K 的诊断写入与生产内核分开，详见 [A81](sage-stores.md)。

INT8 线性层由加载器检查每个矩阵的缩放与旋转元数据。`weight_scale` 和 `scale_weight` 只能出现一种。平铺参数优先于 `params` 内的同名参数。缺省不旋转，启用旋转时默认组长 256。加载器拒绝非对象的 `params`、非布尔旋转标志和非整数的组长，防止错误元数据悄悄改变权重语义。

## 每个引擎的精度策略

`Engine::open` 使用默认 `PrecisionPolicy`。`open_with_precision` 根据组件选项、量化状态与后端能力解析基础 [Plan](../crates/anima-model/src/precision.rs)。模型、设备和用户策略在引擎生命周期内固定。A47 起，符合条件的 CUDA SM89 引擎可按请求在 BF16 Sage 与常规 FP16 两个计划之间切换。模型映射、LoRA 合并副本、设备缓冲和条件缓存都不会跨引擎共享。

完整请求可用 `engine.prepare_precision(&request)?.report()` 提前获取实际计划，`generate` 自身也会检查。`engine.precision()` 只返回最近一次解析的计划，刚打开自适应引擎时仍是基础计划。CLI 在设置 LoRA 和构造请求后执行准备，启动日志和每张图的 JSON 给出 `precision`，另列最终 `memory` 和 `cfg_batch`。准备时间 `precision_init_s` 计入 `load_s`，与 `model_open_s` 分列。比较不同版本的首图耗时应同时核对这些阶段。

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

`backend/nn/wan_vae.py` 与 `modules_forge/packages/huggingface_guess/latent.py` 给出解码路径。按通道还原 z × std + mean，执行 post-quant、初始卷积、残差与 384 维空间注意力、四组残差与三次 2 倍上采样，最后归一化、SiLU、RGB 卷积。单帧因果卷积只访问最后时间片。常规 GPU 路径以 NHWC 布局进行分块 im2col，分块保留完整邻域。Sage 对首个空间卷积和 RGB 输出头使用独立内核。输出范围裁剪至 [−1,1] 后线性映射至 0..255，混合 VAE 直接截断，精确 VAE 按 nearest-even 舍入到 8 位。

## 计算与存储

Precise 使用 FP16 乘数、FP32 累加和残差，注意力 softmax、归一化和调制使用 FP32。BF16、FP32 文件进入 GEMM 时会转 FP16。在 Precise 下，CUDA SM80 起的 64/128 维非因果同头数注意力使用[三项补偿乘积](sdpa.md)和分块在线归一化。Turing 和 VAE 长序列使用 cuBLAS 分片 QK/AV，分数暂存上限 64 MiB。短序列、因果、GQA 使用逐 warp 在线 softmax，可通过 `ANIMA_ONLINE_ATTENTION=1` 强制在线路径。Vulkan 使用独立计算着色器，详见 [设备说明](vulkan.md)。INT8 / FP8 / GGML 量化存储与 LoRA 的适用策略见 [权重说明](weights.md)。

主机负责文件解析、词元化、时间与旋转系数、布局变换、采样积分、CFG、PNG 和可选的一次性 LoRA 合并。正式网络的线性投影、注意力、激活、卷积和归一化由所选 GPU 计算。CPU Offload 仅将部分权重保存在主存。GPU 分配或执行失败会返回错误。[CUDA Graph 实验](cuda.md)已验证静态投影重放。完整去噪尚涉及动态分配、分支和设备读回。

## 安全边界

- 保持 mmap 文件只读且长度不变。拒绝重名、非法数据范围和不兼容量化布局。
- 指令校验覆盖元素数、类型、行跨度、输出长度与索引乘法。设备缓冲由创建引擎独占。CUDA 主机事件必须开启，防止 DMA 未完成时复写固定页缓冲。
- Vulkan 存储、描述符与命令引用由 fence 管理。释放用户句柄不会提前释放未提交命令所需的内存。设备池可用 `Engine::trim` 清空。
- Auto 离线合并先从原始 LoRA 因子计算 FP32 增量，每个适配器独立缩放、舍入到 FP16 并更新 FP16 临时副本。混合文本层再将合并权重扩展到 FP32。新适配器集构造成功后整体替换。合并从只读文件生成独立权重。失败不会累积更改。标签路径限定在指定 LoRA 根目录内。

## SM89 BF16 管线

### 自动选择与显式要求

[Engine](../crates/anima-model/src/lib.rs) 分两次选择。下面的检查适用于 `--precision auto --attention auto`，三个组件也均须为 Auto 或省略。自动选择与切换的实测范围见[数值验证](numerical-validation.md)。

1. 打开模型时，后端须提供 CUDA SM89 BF16 能力，显存模式实际解析为 High，且未要求串行 CFG。引擎按实际模型目录检查 28/40 块主干及每块 20 个矩阵或向量，DiT、文本编码器和 VAE 的映射张量都能读取稠密 BF16 原始值，无量化、无不支持的主干偏置。满足条件时保留两个候选计划，首次使用 BF16 时才建立专用管线。
2. 每张图要求无 LoRA 或仅离线合并支持的稠密 DiT 投影，尺寸 512×512，CFG 不等于 1，正负提示各至多 512 个 T5 词元（含结束符），补齐后均为 512×1024。DPM++ SDE 暂走常规路径。独立调用 `encode_prompts` 或 `decode_latent` 若匹配已准备请求，则继承其选择。没有匹配请求时，前者按文本长度、后者按图像尺寸选择，两者都检查适配器状态。

条件不满足时沿用基础计划，`precision.fallback` 给出原因，缺少快速 FP16 注意力时使用后端原有实现。初始化 Sage 失败会记录错误，本引擎之后保留基础计划。已进入前向计算后若出错，直接返回错误，不重试另一种精度。正常切换会清空文本条件和网络权重缓存，退出 Sage 时释放其独立管线。适配器先按基础计划构造，更新失败保留原状态。在线 LoRA 和不满足共享约束的合并走常规路径。移除后下次请求重新判定。

显式 `--attention sage` 要求使用 Sage，设备、模型、显存或请求不支持时会报错。显式 `--attention fp16` 可在支持的设备上固定旧混合注意力，`--attention reference` 只选择参考注意力。完整历史精度使用 `--precision precise`。Fast、Precise、非 SM89 CUDA 和 Vulkan 均不会自动进入 Sage。Vulkan 的 SPIR-V 和设备资源独立于 CUDA，Vulkan-only 构建不需要 CUDA 工具链。

### 数据流和资源

1. [SagePipeline](../crates/anima-tensor/src/lib.rs) 由 CUDA 后端为每个引擎创建。Qwen 和适配器继续使用共享文本网络，稠密权重从原始类型直接扩到 FP32。每张图都调用 `prepare`，先清除全部交叉 K/V、旧条件和步号，再将 FP32 条件按先负后正转成 BF16，上传到引擎自己的流。即使文本缓存命中或上次生成被取消，也从当前图片的条件重新开始。
2. [BF16 主干](../crates/anima-cuda/src/sage/block.rs) 每步接收 FP32 latent 与时间，按 BF16 边界打包并构建双分支 patch。投影使用 [cuBLASLt](sage-lt.md) 的 BF16 输入输出和 FP32 计算类型。自注意力将 Q、K、V 权重按输出通道拼接后按块缓存。交叉注意力每步计算 Q，首步按块保存条件对应的 INT8 K、E4M3FN V 和两份 FP32 缩放表，后续步骤复用。验证探针或指定细查块可绕开缓存。两路注意力均为 16 头、头宽 128，Q 长 1024，K 分别长 1024 和 512。层归一化用 FP32 归约，调制和门控残差写回 BF16。
3. [Sage 内核](../crates/anima-cuda/src/sage/mod.rs) 由 Rust 生成 PTX 8.7，交由 CUDA 驱动加载。按 HND 排列的 BF16 输入经 K 中心化和逐线程量化，QK 用 INT8 乘法和 INT32 累加。在线 softmax 用 FP32 分母，PV 使用 E4M3 乘数、FP16 分块累加和 FP32 运行和，最终写 BF16。每步完成后将两路预测转成 FP32，以正、负顺序交还模型层。采样器按分支计算 `x − σv`，再用 FP32 合并 CFG。
4. [Wan 解码器](../crates/anima-cuda/src/sage/vae.rs) 仅打包因果卷积核的最后一片。1×1 直接投影，首个 16 通道空间卷积用隐式 Tensor Core GEMM，普通 3×3 按 64 或 32 通道分组展开，最近邻上采样合入邻域读取。96→3 输出头使用共享内存和 FP32 标量 FMA。归一化采用半 warp 的 4×4 求和树。空间 SDPA 以 128 键分块，使用 BF16 乘数和 FP32 在线统计，独立于 DiT 的 INT8/FP8 注意力。各舍入位置和失败实验见 [A46 验证](sage-vae.md)。

DiT 与 VAE 各复用一份 32 MiB cuBLASLt 工作区。稠密投影只在 beta=0 且完整覆盖输出时略过清零。每次仍查询首个启发式候选，布局与算法复用试验未保留。VAE 额外限制 split-K。[Lt 实验](sage-lt.md)记录了这些选择的依据。`resident_bytes` 计入工作区、设备权重、旋转表、当前条件和已生成的跨步 K/V。激活和解码结果随调用释放。`Engine::memory` 将这部分常驻量加到后端跟踪的当前值和历史峰值上，未覆盖所有 Sage 临时分配。驱动占用和进程峰值需要另行采样。

### 构建和证据范围

[构建脚本](../crates/anima-cuda/build.rs) 在 `ANIMA_EMBED_PTX=1` 时使用构建机 NVRTC 生成通用 compute_75、compute_80 PTX，以及 compute_89 的 DiT 和 VAE 辅助内核。未嵌入时，开发构建在运行期间用 NVRTC 编译辅助内核。Sage 的 Q/K 量化、V 打包和注意力 PTX 由 Rust 直接生成。Vulkan-only 构建不需要这些模块。

[check_sage 示例](../crates/anima-cuda/examples/check_sage/main.rs) 的 `--sample` 和 `--vae` 通过 Engine 调用显式 Sage 管线。历史提交 `ebf553a` 的[自由采样验证](sage-validation.md)保留第 3 步 K 均值修复和当时的 VAE、RGB 差异。A46 在标准版实测三种 12 步采样，CLI 各 55 个节点均与默认 Forge 参考逐字节一致。[固定输入与自由采样报告](sage-vae.md)单列 88 个实际解码器节点和 29 个归一化回放。该组结果仅覆盖所列 SM89 请求，独立发行包另行验收。

## 上游核对

[Anima 官方说明](https://huggingface.co/circlestone-labs/Anima)用于核对模型生态和组件。[Forge Classic](https://github.com/Haoming02/sd-webui-forge-classic) 的本机版本及真实文件头决定这里的计算细节。[ComfyUI Predict2](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/cosmos/predict2.py) 与 [Diffusers Cosmos](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_cosmos.py) 用于核对主干结构。[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)、[GGML Vulkan](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan)、[Candle](https://github.com/huggingface/candle) 和 [FlashAttention](https://github.com/Dao-AILab/flash-attention) 用于比较独立后端、量化存储与注意力实现路线。
## Auto 请求与独立组件的绑定

`Engine::prepare_precision(&request)` 在引擎和原始模型目录已知后，检查实际请求的尺寸、CFG、采样器和两支提示。生成也会重新执行这一选择。自适应引擎只记录最近准备的一对提示与尺寸，独立 `encode_prompts` 对两条字符串进行精确匹配，`decode_latent` 对宽高进行匹配。匹配时沿用该请求包含 CFG 与采样器限制在内的计划。无关输入使这次绑定失效。不同请求若恰好有相同提示或尺寸，应重新准备请求，或先调用 `clear_prepared_precision()` 再单独编码或解码。该操作只解除绑定，`precision()` 仍返回最近一次生效的计划。

成功替换或清除适配器会解除绑定，失败则保留旧请求。BF16 来源直接展开和经 FP16 舍入的文本缓存不共用。引擎把已校验的 `Weights` 传给 `Backend::sage_pipeline`，克隆只增加只读映射和张量目录的引用计数。切换时无须重新查找路径，禁止在任何引用存活时修改或截断映射文件。自定义后端若实现过这一方法，参数需要从两个路径改为两个 `&anima_loader::Weights`。

`sage_auto` 的 SM89 实卡测试对照独立的显式精度引擎。512×384 准备后的正负条件、CFG 1 的 512² 独立解码与解除绑定后的同一 latent 解码全部逐浮点位一致。测试还覆盖无效 LoRA 路径、成功卸载、交换提示次序和长短条件往返。固定 latent 仅用于解码对照。
## 跨精度复用离线 LoRA

所有适配器都完全匹配，且只包含每块自注意力与交叉注意力的 Q、K、V、输出投影和 MLP 两层时，SM89 管线可共享 `MergedDit`。Rust 按请求顺序在 FP16 临时矩阵上累加已舍入的增量。成功后整体替换不可变映射，Sage 上传时再将命中的矩阵转成 BF16，未命中矩阵直接取原始权重。拼接 QKV 和单投影使用同一个入口。CFG=1 等回退请求按需上传 FP16 临时矩阵。设备端只保留当前计划需要的形式。

调用 `merge_loras`、`set_loras` 或卸载时，先校验并建立新状态。成功后清除条件、准备请求、派生权重及拼接投影、交叉注意力 KV。失败保留旧状态。覆盖全部十类投影时，主机临时矩阵的常驻量为 28 层 3.28125 GiB 或 40 层 4.6875 GiB，切换期间可同时持有新旧两份，另计因子、工作缓冲和内存映射。这个成本未计入设备显存统计。
### 混合 DiT 与文本分支的切换

在有两个候选计划的引擎里，离线合并先在主机上完整构造。即使含文本投影或未匹配项，矩阵也在旧计划释放后、实际前向第一次读取时才上传。引擎另存回退标记，防止把包含文本的临时矩阵交给 Sage。纯 FP16、Precise 和 Vulkan 独立计划保持原有上传方式。分配大块合并目标和底模转换缓冲前尝试预留容量，出错时保留原映射。系统级 OOM 仍可能终止进程。

实卡使用含 280 个 DiT 和 196 个 Qwen 目标的真实适配器，从常驻的 Sage 引擎切换。全部合并完、释放旧资源和闲置池、尚未开始下一次推理时，后端只跟踪到 1 MiB。原来在切换期间要为这 476 个派生矩阵预先上传 5,040 MiB（3,360 MiB FP16 主干，1,680 MiB FP32 文本）。该数值按矩阵形状计算，不能当作整卡峰值的实测降幅。该文件的 28 层主机合并临时量约为 4,200 MiB。实际生成仍会占用对应设备矩阵。

## 显式 Sage 的图像尺寸

`anima_tensor::supported_sage_size` 限制入口几何，先验证宽高再计算地址。`SagePipeline::prepare_image` 和 `decode_image` 用像素宽高，旧接口保留 512² 语义。请求报告按实际宽高写入 `resolution`。切换方向时按行列数一起刷新 RoPE 表，替换条件前释放整组交叉注意力缓存。权重仍由本引擎和流拥有。

空间输入为每个分支 M=(H/16)×(W/16) 行。逐头量化的查询按 128 行、键按 64 行对齐。矩形请求中两者均从 3952 补至 3968。softmax 排除补齐的键，输出转换从各头独立的真实行读取，丢弃填充查询。交叉注意力仍使用全部 512 个条件键。

Wan 逐层分别维护 H 和 W。空间注意力以 64 个查询和 128 个键为一块，15808 行时最后一块仅 64 个键参与归约和 PV。卷积按最多 8192 行展开。普通尾块按真实长度创建 Lt 描述符。混用两种归约顺序的残差卷积和 96 通道的 4096 行尾块保持完整 Lt 分块，按实际行数写回。权重缓存按参数名、大小和通道顺序区分。两个矩形的三层残差在第一层卷积后各保留两行重叠数据，使后续 3×3 邻域能读取同一侧的舍入结果。详见[卷积逐条核验](sage-vae.md)。

### SM89 V 存储

`sage::value_kernel` 根据未补零的键长选择内核。512 和 1024 继续使用原向量调度。2304、3952 与 4096 用 18、31 和 32 个完整 warp 处理八个相邻通道，各线程装载置换后的四行。3952 的输入保持真实步幅，输出步幅 3968，最后四个线程不读输入且写零。两次取最大值之间使用 CTA 屏障，空闲 lane 读取首个有效部分最大值，避免在非二次幂归约中丢掉某些 warp。其他长度保留逐通道通用实现。
