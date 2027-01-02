# 本机 Forge Neo 的混合精度

[A97](sage-text-memory.md) 沿用 BF16 Sage 参考。压缩的是原生 BF16 文本权重的常驻副本，展开后仍做 FP32 投影。双路条件在设备端执行最近偶数舍入，非有限输入失败。

完整 Forge 的 Euler Uniform 由 CPU arange 先生成整数再除以步数。独立 Precise 的速度预测使用主机 linspace。两条路径不能按实数代数等价合并。

[ConvRot256](convrot-block.md) 对照只取默认 Forge 的 640 个 TensorWiseINT8Layout、SM89 Sage 和合批 CFG。以原始 BF16 输入检验逐行 FP32 峰值、BF16 除法与舍入，整数累加结束依次乘激活与权重比例。显式 FP16 数据不能替代此参考。

A81 的 [23 条轨迹](benchmark/sage-a81-regression.csv)逐条核验实际 BF16 与 Sage 路由，对应独立默认参考。显式 FP16 与 Precise 继续单独计分。

**本机无精度开关时，标准模型的 DiT 和 Wan 解码器实际用 BF16，Qwen 和条件适配器实际用 FP32。** DiT 的 SageAttention 2 在这张 SM89 上进一步将 Q/K 量化为 INT8、V 量化为 E4M3FN。旧性能表强制三组件 FP16 和 PyTorch 注意力，DiT 用 FP16 投影、FP32 块残差与 cuDNN Flash SDPA。两种运行配置的首步预测已经不同，不能共用一套参考。

## 测量边界

在 Windows、RTX 4080 SUPER 32760 MiB、驱动 621.14、Python 3.13.11、PyTorch 2.10.0+cu130、Comfy Kitchen 0.2.45 上，使用本机 Forge Neo 2.34 隔离副本的原始 `webui.py` 初始化和 `processing.process_images`。隔离副本不读用户 WebUI 设置和启动器参数。下文的“缺省”指仅保留离线测试开关，没有指定浮点类型或注意力的这次实测。此结论不外推至其他显卡或用户自行配置的启动参数。

| 项目 | 缺省 `--profile default` | 对照 `--profile fp16` |
|---|---|---|
| 额外 Forge 参数 | 无 | `--fp16-unet --fp16-text-enc --fp16-vae --use-pytorch-cross-attention` |
| matmul TF32 / cuDNN TF32 许可 | 关 / 开 | 关 / 关 |
| FP16 累加许可 | 关 | 关 |
| GEMM FP16 / BF16 低精度归约许可 | 开 / 开 | 关 / 开 |
| 数学 SDPA 允许低精度归约 | 开 | 开 |
| 模型、文本、VAE 参数 | 全 BF16 | DiT 和 VAE 全 FP16，文本的两张词表保留 BF16 |
| 当前原生入口 | A47 起，符合条件的 CUDA SM89 请求由 Auto 选择 Sage。也可用 `--precision auto --attention sage` 显式要求 | 支持混合 FP16 注意力的设备用 `--precision auto --attention fp16` 固定旧路径 |

**按运行日志中的实际计划选择参考。** 仅凭 `precision.mode=auto` 无法区分两套计算。若 `precision.sage=true`、`dit=bf16`、`source_text_weights=true`，原始文本权重直接扩至 FP32，DiT 使用 BF16 和 SageAttention 2，Wan 解码器使用 BF16。该组合对照 Forge 缺省采集。重放历史 FP16 用例时固定 `--attention fp16`，保留原 CFG 执行方式，核对文本权重是否经过 FP16 舍入。Precise 继续使用单独的[高精度参考](numerical-validation.md)。

自动选择要求引擎、三组件和注意力均为 Auto，CUDA SM89、High 显存模式、28 或 40 块稠密 BF16 组件、无不支持的主干偏置，CFG 不等于 1、正负分支合批，每支含结束符的 T5 词元数至多 512。512² 还允许完整匹配十类 DiT 投影的离线 LoRA。768²、1024² 和两种 832×1216 方向仅限 28 块、无 LoRA、DPM++ 2M Normal，引擎创建时可用显存至少 12 GiB。DPM++ SDE 暂不自动启用 Sage。其他请求按[引擎选择规则](architecture.md)执行，并记录 `precision.fallback`。Vulkan 和其他 CUDA 架构使用各自的原生路径。

实测的标准版 SafeTensors 文件头中，DiT 有 1,956,405,248 个 BF16 参数，适配器有 134,663,680 个 BF16 参数。`backend/loader.py::process_anima` 把适配器交给文本侧。Qwen 独立文件有 596,049,920 个 BF16 参数，VAE 文件有 126,892,531 个 BF16 参数。显式 FP16 对照加载后文本有 542,232,064 个 FP16 参数和 188,481,536 个 BF16 参数，后者由 151936×1024 和 32128×1024 两张表组成。两套模式都观察到 FP32 的词嵌入输出及 FP32 的文本线性层输入。只查看参数总数或模型文件头会误判实际计算。

## 逐层精度映射

下表专指标准版、单帧、无 LoRA、512²、短提示。为缩短表格，B 表示 BF16，H 表示 FP16，F 表示 FP32，D 表示缺省为 B、对照为 H，R 表示缺省为 B、对照为 F。I/O 取自实际 Tensor。累加列中“推断”由符号、源码或开关支持，未直接读取 GPU 寄存器。临时张量只列可观察或可由源码确定的部分。原生实现列用于解释差异，数值通过还须独立运行完整差分。

| 节点 | 加载权重 | 输入→输出 | 累加、临时值 | 实测 Forge 实现 | AnimaRust 的 Sage 与常规 FP16 对照 |
|---|---|---|---|---|---|
| Qwen 词嵌入、T5 词嵌入 | B | 整数→F | 选行、转 F | `_comfy.py` 与 `llm_adapter.embed` | 按行读取，ID 要求完全相等 |
| Qwen 28 层、adapter 6 层投影 | D | F→F | 权重转 F，F 累加 | `aten.linear`、`ampere_sgemm` | 稠密 `TextGemm` 用 F。Sage 从原 B 扩到 F，常规对照先转 H 再扩到 F |
| Qwen RMSNorm、RoPE | D | F→F | F 平方和与旋转表 | `aten.rms_norm`、`comfy_kitchen.apply_rope_split_half` | F，16/8 分头，旋转底数 10⁶ |
| Qwen GQA | — | F→F | F mask、logits、softmax 和输出 | 掩码 SDPA，短序列观测到两个 `gemmSN` 和 `softmax_warp_forward<float,float,float>` | 专用因果归约，长提示需单独检验 |
| Qwen SwiGLU、残差 | D | F→F | F SiLU、逐项乘加 | `llama.py::TransformerBlock` | F 激活，矩阵输入维持 F |
| Adapter RMSNorm、RoPE、GELU | D | F→F | F 三角函数、乘积、残差 | `anima.py::TransformerBlock`、`aten.addcmul` | F 旋转与激活 |
| Adapter 自注意力、交叉注意力 | — | F→F | F 统计，SM80 快速 FP32 乘积 | `fmha_cutlassF_f32_aligned_64x64_rf_sm80` | 在设备支持时使用[补偿乘积](sdpa.md)，与普通 SGEMM 的 TF32 许可独立 |
| 条件加权与补齐 | — | F→F→D | F 权重、填零至至少 512 | `anima_engine.py::_preprocess`，KModel 再转 D | 仅 T5 输出加权，零键参与 softmax |
| 噪声、latent、sigma | — | F→F | F 历史状态 | CPU 生成噪声，GPU 采样 | Rust 独立 CPU RNG 与积分器，逐步比对 |
| 输入 patch、时间投影 | D | D→D | 正余弦 F，转 D 后做投影和时间 RMSNorm | `x_embedder`、`t_embedder`、`t_embedding_norm` | D 乘数，F 累加，时间向量在投影前舍入。Sage 在 GPU 生成两路时间向量 |
| 调制、SiLU、gate | D | D→D | D 局部投影加共享投影，D 的 `1 + scale` | 合并 CFG 首块用 WMMA，串行为 GEMV | Sage 以两路 B 投影，局部加共享结果、缩放加一各舍入 B。H 对照需区分串行与合批 |
| AdaLN、块残差 | — | R→R | 层归一化 F 统计，`addcmul` 后转 D 送入分支 | H 对照在第一个块前显式 `.float()`，B 缺省除法和输出回 B | Sage 的 LayerNorm、调制和门控残差各自写 B，H 对照保留 F 残差 |
| DiT Q/K/V、MLP、输出投影 | D | D→D | Tensor Core F 累加，B 分段归约精度未锁定 | `cutlass_80_tensorop_*_s16816gemm`、`ampere_*_s1688gemm` | Sage 的 [cuBLASLt](sage-lt.md) 用 B 输入输出、F 计算类型。自注意力合并 QKV，交叉 K/V 在同图后续步骤复用量化值和 F 缩放表。H 对照部分中间存储为 F |
| DiT 自注意力 RMS + RoPE | D | D→D | 频率指数、幂和倒数 H，位置和三角表 F。对照在 RMS 和旋转之间舍入 H | `comfy_kitchen.rms_rope_split_half`，44/42/42 | Sage [归一化和旋转](../crates/anima-cuda/src/sage/norm.rs)用 F 统计，乘 gamma 后和旋转后各舍入 B。H 对照在相应位置舍入 H |
| DiT 交叉 Q/K 归一化 | D | D→D | RMSNorm 统计 F，乘完权重后转 D | `aten.rms_norm` | F 统计后转 D，归约顺序与自注意力不同 |
| DiT 注意力，缺省 | — | B→B | Q/K 逐线程 INT8，V 为 E4M3FN，缩放 F，PV 为 F+H | `sageattention_qattn_sm89.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf` | [原生 SM89 PTX](../crates/anima-cuda/src/sage/attention.rs) 用 INT32 累加 QK、F 在线归约、E4M3 PV、H 分块累加和 F 运行和，写回 B |
| DiT 注意力，FP16 对照 | — | H→H | 64×64×128 分块，softmax 内部寄存器精度未直接证实 | `cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f16_knob_3_64x64x128_4x1x1_kernel0_0` | H 乘积、F 在线归约，归约及概率舍入仍需逐值核查 |
| GELU、末层 | D | D→D | R 在进入末层前转 D，LayerNorm 输出 D | `aten.gelu`、`FinalLayer` | GEMM 与 GELU 边界按 D 舍入，最终解包按 h,w,c |
| CFG、DPM++ 2M | — | D→F | 正负分别转 F 后计算 x₀，F 的差、比例、历史 | `k_model.py`、`sampling_function.py`、`k_diffusion/sampling.py` | 对照要区分先组合速度或先组合 x₀ 的舍入次序 |
| Wan 反归一化与卷积 | D | F→D→D | Wan21 逐通道 F，cuDNN 隐式 GEMM F 累加 | 单帧因果核取最后切片，`aten.conv2d` 和 `xmma_fprop_implicit_gemm` | Sage 的 1×1 直接投影，首个 3×3 隐式 GEMM，普通 3×3 分 64 或 32 通道展开，输出头用 F 标量 FMA。卷积和偏置分别舍入 B，H 对照按 H 边界处理 |
| Wan 归一化、SiLU、上采样 | D | D→D | `linalg_vector_norm` 输出 D，归一化后乘 √C 和 gamma | `RMS_norm`、`nearest-exact`，无 GroupNorm | Sage 半 warp 按 4×4 顺序做 F 归约，√C 系数保留 F，分母、商、乘 √C、乘 gamma 及 SiLU 各舍入 B。H 对照采用 H 边界 |
| Wan 注意力 | D | D→D | QKV 卷积输出 D，头宽 384 | `fmha_cutlassF_{bf16,f16}_aligned_32x128_gmem_sm80` | [Sage VAE](../crates/anima-cuda/src/sage/vae.cu) 分 128 键更新，每块分四组求分母，B 乘数、F 在线 softmax 与累加。常规 H 对照使用 F 注意力 |
| Wan 输出、像素 | — | D→F→U8 | F 裁剪、缩放 | `processing.py` 的 `astype(np.uint8)` 截断 | Auto 按完整 Forge 比较，Precise 按历史参考的 ties-to-even |

缺省配置的 matmul TF32 关闭与 cuDNN TF32 许可开启同时存在，观察到的主要卷积为 BF16 Tensor Core，不能由许可开关推导某个算子使用 TF32。对照配置的 cuDNN 注意力为封闭内核，未通过符号确定全部累加、softmax 行和及其内部舍入细节。分析器记录了实际发射的内核，未获得 Tensor Core 利用率、占用率等硬件计数器。

## 固定输入与运行配置复核

- 从 `fp16-serial/diag` 独立读取 Qwen 和 adapter 第一层 Q 投影的输入、输出和加载后权重。Qwen 中 29,696 个输入有 29,685 个无法精确表示为 H。CPU SGEMM 重算相对 RMSE 为 2.49×10⁻⁷，先把输入舍入到 H 则为 1.23×10⁻⁴。adapter 对应为 2.19×10⁻⁷ 和 1.69×10⁻⁴。两个投影的原文件 B 权重中分别有 324 和 221 个元素变化，B→H→F 与加载值全部一致。第一块自注意力 Q/K 归一化权重也分别有 66 和 64 个元素在转 H 时变化。
- FP16 串行配置，第一块的自注意力 AdaLN 输入与输出各有 2,097,152 个元素。局部投影加全局投影后舍入 H，`1+scale` 再舍入 H，按 F 分开做乘法与加法，末尾舍入 H，全量一致。省略第二次 H 舍入有 3,771 个值不同，模拟 FMA 则有 123 个值不同。此测试只用于解释舍入位置。
- 对照配置 DPM++ 2M，合并 CFG 每步实际为 `[1,0]` 即负、正。串行每步为 `[0]`、`[1]`。两个运行的词元、条件、噪声、输入 patch 一致，首个观测到的不同点是时间嵌入 `linear_1` 的 48 个值。第一块自注意力调制的两个线性层分别相差 7 和 698 个值。首步正向预测相对 RMSE 为 0.000453，末步 latent 为 **0.035927**，已超过 0.02。不能用合并 CFG 的参考验收串行路径。
- 5 组共 3,932,160 个通道的 RGB 与 `floor((clamp(vae,-1,1)+1)*127.5)` 完全相同。仅 FP16 合并 DPM++ 2M 就有 385,167 个通道与 ties-to-even 不同。
- SM89 上 SageAttention 的 Q/K 逐线程量化、V 的 E4M3FN 缓冲和 F 缩放表均由 Dispatch 记录。安装包 `sageattention/core.py` 按架构和 CUDA 版本分派，SM75 走独立 Triton 分支，SM80/86 的 PV 操作数为 H，SM89 根据版本选择 F+F 或 F+H。仅 SM89 的本次 F+H 分支经过实卡检查。

## 首步 DiT 舍入实验

[只读诊断工具](../tools/check_forge_dit.py)在 CPU 上读取已经捕获的算子输入、输出和原始模型文件。下列数字是每种运算次序与 Forge 对应层输出**数值不等的元素数**。除另有说明外使用 `fp16-serial` 第一步正向条件。全部 Q/K/V 都来自这次独立采样，SDPA 的比较点为输出投影之前，形状为 1024×16×128。每组算子独立重算，诊断没有参与采样。NumPy 2.3.5 的 FP32 矩阵乘法、归约、三角函数和倒平方根的舍入与 GPU 有差异，不能据此推断整网差分合格。

### 自注意力与交叉注意力的 RMS

从 `diag/kernels.json` 取 DiT 第一块中 `rope_kernel` 和 `vectorized_layer_norm_kernel<Half,float,true>` 对应的实际符号。用 `cuobjdump --dump-sass --gpu-architecture sm_89 --function <符号> <文件>` 只读检查本机 `comfy_kitchen/backends/cuda/_C.abi3.pyd`。检查 `torch/lib/torch_cuda.dll` 用其中的 `sm_86` 版本，此安装不含专用 SM89 映像。两者头宽均为 128，每个 warp 先在各 lane 串行累计四个平方，再按 16、8、4、2、1 的步长相加并广播。两者取数有以下区别。

- 自注意力的 lane `i` 依次取 `i, i+32, i+64, i+96`。用 F 计算 `(x * inv_rms) * weight`，写入 H 后再转 F 参与 split-half 旋转，旋转结果写回 H。这与历史 Precise 参考的 F 路径不同。
- 交叉注意力的 lane `i` 从 `4*i` 开始连续读取四个 H。归一化乘法与权重乘法均为 F，最后写入 H，V 为恒等映射。K 有 1,048,576 个元素，其中 63,488 个非零，填零行仍全部参与比较。

| 固定输入 | Q 不等数 | K 不等数 |
|---|---:|---:|
| 自注意力，乘权重后舍入 H 再旋转 | 28 | 27 |
| 自注意力，直到旋转完成才舍入 H | 217,109 | 217,524 |
| 交叉注意力，乘权重后舍入 H | 52 | 1 |
| 交叉注意力，乘权重前再舍入一次 H | 514,895 | 15,455 |

### cuDNN Flash 注意力

从 profiler 内核名得知候选 tile 为 64×64×128。重算时按键位置正向遍历，每次处理 64 列。基准候选对 F 的 QK 分数先乘 `1/sqrt(128)` 再乘 `log2(e)`，两次分别舍入 F。对当前和先前的所有列更新行最大值，用 `exp2` 重标已累积的分母和输出。新增未归一化指数按 F 计入分母，舍入为 H 后与 V 相乘，结果累加到 F，最后除以分母并舍入 H。一次仅替换表中的一个条件，第二组使用 `fp16-euler` 的合并 CFG 再测。

| SDPA 候选，2,097,152 元素 | DPM++ 2M 串行 CFG | Euler 合并 CFG |
|---|---:|---:|
| 64 列正向 | 16,956 | 16,898 |
| 32 列 | 187,649 | 186,551 |
| 128 列 | 210,286 | 210,059 |
| 64 列反向 | 531,375 | 530,763 |
| 不将指数舍入 H 就与 V 相乘 | 435,796 | 433,853 |
| 分母也使用舍入 H 后的指数 | 24,826 | 25,275 |
| 按当前分母归一化后舍入 H，再与 V 相乘 | 582,465 | 580,973 |
| QK 除以 √128 后舍入 H | 414,857 | 415,456 |
| 合并两个缩放常量后做一次 F 乘法 | 17,551 | 17,295 |

这支持 64 列正向更新、指数作乘数前舍入 H、分母保留 F 的实现。两个缩放常量的处理次序影响较小，CPU 对照不能确定 cuDNN 的精确指令顺序。这里没有使用 CPU 结果替代 Forge 参考。

### 最后一层

Dispatch 记录 `block27` 输出 F，末层 LayerNorm、两个加法、`addcmul` 和 Linear 均输出 H。将最后一个块的残差先舍入 H，按 F 统计 LayerNorm 再转 H，与观测到的 2,097,152 个归一化输出有 305 个不同。省略输入转换后有 643,534 个不同。

令 `g = H(local + shared[:4096])`，前后两半分别给出 shift 和 scale。用捕获的 LayerNorm 输出 `z` 和原文件加载的 H 权重验证 65,536 个末层投影输出。输入为 `H(shift + z * H(1 + scale))` 时有 614 个值不同。省略 `1 + scale` 的 H 舍入后有 13,983 个不同。在加 shift 前另将乘积舍入 H 后有 28,849 个不同。按 `(h,w,c)` 解包实际线性层输出与 `pred` 全部相等。

## 复现完整参考

选用新的输出目录。原安装只读，工具在输出树复制必要代码，禁写字节码，禁用额外扩展和下载。权重沿用原路径。工具不替换网络层、不改变预测、不回灌参考中间值。常规节点和原有诊断使用小端 FP32，`--sage`、`--block-inputs`、`--trace-dit` 附加目录保留实际数据类型。打开 profiler 或导出后耗时不可作为性能数据。

```powershell
$root = 'G:\sd-webui-forge-neo-aki-v1'
$forge = Join-Path $root 'sd-webui-forge-classic'
$py = Join-Path $root 'python\python.exe'
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-default --dispatch --kernels
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-fp16 --profile fp16 --dispatch --kernels
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-serial --profile fp16 --serial --dispatch --kernels
& $py -I -B tools/check_forge_precision.py artifacts/new-default
& $py -I -B tools/check_forge_precision.py --diagnose artifacts/new-fp16 artifacts/new-serial
$env:OPENBLAS_NUM_THREADS = '1'
& $py -I -B tools/check_forge_dit.py artifacts/new-serial
```

使用 `--solver euler` 对应 Uniform、`--solver euler-a` 对应 Simple、`--solver dpmpp-2m` 对应 Normal。Uniform 沿用 [Forge 基准](forge-benchmark.md) 的显式网格，后两者使用原始调度器。图像为 512²，12 步，CFG 4，shift 1，CPU 种子 1234，标准版、Qwen、Qwen Image VAE，正负提示取自 [forge_bench.py](../tools/forge_bench.py)。`manifest.json` 记录参数、来源哈希、全部节点和实际时间步。详细 I/O、参数、调用和内核在 `diag/{layers,tensors,calls,kernels}.json`。分析器采样 Qwen、适配器和 DiT 的首次第 0 块以及首次 VAE decoder，当前文本先算负提示。Dispatch 是选定算子的调用清单，包含诊断读回操作。每个独立工作进程只运行单图。

| 本地目录 `artifacts/mp-forge/` 下 | 模式 | 采样器 | CFG | 节点数 | 解码像素 SHA256 前 16 位 |
|---|---|---|---|---:|---|
| `default` | 缺省 | DPM++ 2M | 合并 | 55 | `d4e8da1a9abc0140` |
| `fp16` | 对照 | DPM++ 2M | 合并 | 55 | `93f67ac88a0eff1c` |
| `fp16-serial` | 对照 | DPM++ 2M | 串行 | 55 | `4851865a07745d56` |
| `fp16-euler` | 对照 | Euler | 合并 | 55 | `47a77e956bd34a78` |
| `fp16-euler-a-v2` | 对照 | Euler A | 合并 | 55 | `f2da665c5c077d0c` |

三种合并 FP16 的像素摘要与历史 [Euler](benchmark/forge.json)、[Euler A](benchmark/forge-euler-a.json)、[DPM++ 2M](benchmark/forge-dpmpp-2m.json) 首图逐字节一致。Euler A 的初始噪声及 11 份祖先增量与独立 Torch CPU 发生器的连续输出逐个相等。第一轮 `fp16-euler-a` 因 RF 包装器按位置传 callback 而中止，原目录保留，使用签名绑定修正后重跑。上述结果核验的是 Python 参考，Rust 验收仍需用原 [阈值](../tools/fp16-flow.json) 逐层核对，包含全部去噪步骤、VAE 和 RGB。单算子结果不能代替完整采样。

## LoRA 与量化模型

同卡另跑四组完整 `process_images`。除模型、LoRA 和精度开关外，均采用上面的 DPM++ 2M / Normal 参数和合并 CFG。下表同时列出模型加载类型和实测的算子类型。对于 PyTorch 的封装张量，`parameter.dtype` 可能是逻辑输出类型，检查 `_qdata` 或 `gguf_cls` 才能辨认物理存储。

| 参考目录 | 文件及实测节点 | 权重、输入与输出 | 累加、暂存和实际算子 | 与 AnimaRust 的差异 |
|---|---|---|---|---|
| `fp16-lora-v2` | 标准版 + `jinchi_style_anima_v1.safetensors:0.6`，55 节点 | LoRA 文件 H，rank 32，280 处匹配，未跳过。底模 H，合并结果 H | 通过内置 `sd_forge_lora` 的 `load_lora_for_models`，`online_mode=False`。实测 280 次 F×F→F 的 `aten.mm`，F 缩放，转 H 后加至临时 H 权重 | 原生默认对未旋转输入执行 H 低秩分支。对照需另测非破坏性合并、多个适配器和热切换 |
| `quant-fp8` | `anima-base-v1.0-fp8.safetensors`，55 节点 | 250 个 `TensorCoreFP8E4M3Layout`，外层 B→B，激活进入量化层前由 B 转 E4M3FN，F 缩放 | 前两块为 B，首个量化 Q 投影在 block2。Dispatch 观察到 `comfy_kitchen.quantize_fp8`。本次仅采样 block0 内核，未直接确认量化层硬件乘法和累加精度 | 原生压缩存储，实际矩阵按 H 乘数、F 累加。不能按 FP8 Tensor Core 对比 |
| `quant-gguf` | `anima-base-v1.0-Q4_K_S.gguf`，55 节点 | 450 个 Q4_K、60 个 Q5_K 模块。外置 Qwen 为 F，内置 adapter 为 H，DiT、VAE 为 B | `ForgeOperationsGGUF.Linear` 解包，首个 Q 投影实测 B 的乘、减和 B×B→B，Tensor Core F 累加。adapter 对应 H。此处未测整合式 GGUF | 原生量化矩阵解码后使用 H 乘数，条件与普通标准版对照须分开 |
| `quant-int8` | `Anima-2.9B-preview-v1_int8_convrot.safetensors`，67 节点 | 640 个 `TensorWiseINT8Layout`，底层 INT8，外层 B→B | 首块 16 次 `quantize_int8_rowwise_convrot64_kernel`，6 次 `int8_gemv2_dequant_warp_kernel`，10 次 CUTLASS 16×8×32 Tensor Core 整数乘加。符号含 I32 累加、F 缩放、B 写出 | 原生的 W8A16 路径与 Forge 逐行动态量化 W8A8 不可直接等同 |

这四次均通过 CPU 随机数、时间网格、正负条件调用、有限值、VAE→RGB、PNG 摘要复核。按表格顺序，解码 RGB SHA256 前 16 位为 `4aafd35072cb6abb`、`284098380ff5b43f`、`136aeddb552cd83b`、`03ac308d8c78a5a1`。首次 `fp16-lora` 因禁用扩展后未设置发现目录中止，修复为在隔离副本创建空目录并按原路径加载指定适配器。原始安装和权重均未改写。LoRA 在线模式、文本或 adapter LoRA 对上述精度的影响尚未通过完整 Forge 实测。

```powershell
$style = Join-Path $forge 'models/Lora/Style/jinchi_style_anima_v1.safetensors'
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-lora --profile fp16 --lora "${style}:0.6" --dispatch --kernels
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-fp8 --model artifacts/quant/anima-base-v1.0-fp8.safetensors --dispatch --kernels
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-gguf --model artifacts/quant/anima-base-v1.0-Q4_K_S.gguf --dispatch --kernels
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-int8 --model "$forge/models/Stable-diffusion/Anima-2.9B-preview-v1_int8_convrot.safetensors" --dispatch --kernels
& $py -I -B tools/check_forge_precision.py artifacts/new-lora artifacts/new-fp8 artifacts/new-gguf artifacts/new-int8
```

## 混合矩阵投影的回归

测量对象为 RTX 4080 SUPER 与本机 CUDA 12 库。驱动、库版本、工作空间或形状改变后需重新验证。以下均用同一输入分离算子。

- 在 7,744 个归约与归一化候选中，按线程累加分母、跨 tile 保留各线程和、最后按子组归约再乘近似倒数的实现使首块注意力全等。见 `tools/probe_mixed_softmax.py` 与 `artifacts/mp/softmax-run{1,2}`，双端实测结果另见[轨迹矩阵](mixed-matrix.md)。
- Qwen eager 的两个旋转乘积先各自舍入 FP32，再相加。修改后 CUDA 的正负文本嵌入均逐位一致，仍有 adapter 差异。严格 FP32 cuBLASLt 的 bias epilogue 配合 4 MiB 工作空间时，31 行 adapter 的两次 MLP 投影差了 117486/126976 和 802/31744 个值，9 行第二次差 7959/9216。限制到本机参考使用的 1 MiB 后，四个投影全等。见 `artifacts/mp/lt12-test.log`、`mlp-a11.log`。
- DiT 首块的自注意力、交叉注意力和 8388608 个 GELU 输出全等后，第二次 MLP 投影仍有 65801/2097152 处不同。cuBLAS 将 K 拆成三段累加。对 13 个行数、5 组投影形状进行独立比较，见 `artifacts/mp/dit-gemm12.log`。对 K=8192、N=2048、M≥1024 的打包投影使用零工作空间 cuBLASLt，FP16 输入、FP32 累加和输出，再按模型边界舍入。A12 四组无 LoRA CUDA 自由采样的全部 latent 逐字节一致。未改 Precise 的矩阵分段。
Vulkan 混合文本投影复测了 M=2..1024、八种 N/K 与偏置组合。最初 8184 组中 8171 组能用一条累加链或四条交替累加链描述。各段长度为 K 除以分段数向上取整，四路每 8 项轮换一次，最后合并两个二元和。部分带偏置的原地归约在首段完成时加偏置。实测范围由 `crates/anima-vulkan/src/text_reduction.rs` 记录，未覆盖的形状仍执行完整 FP32 投影。A14 的两端完整轨迹见[独立验证](mixed-matrix.md)。实测离线 LoRA 舍入和 VAE 偏置的核验见[合并回归](mixed-matrix.md)和[卷积探针](vae-benchmark.md)。
## Qwen 长序列的后端切换

本机 `backend/operations.py` 在 Q 元素数小于 131072 时沿用 PyTorch 短路径。单图、16 头、每头 128 个值时分界为 64 词元。29 行实测首行就是对应 V。687 行的首行有 862/2048 个值与直接取 V 不同。采用截断高位与舍入低位两部分后，首行全等。这项测量只覆盖本机显式 PyTorch 注意力和 FP32 文本。

| 层 | 权重 | 输入与输出 | 累加及临时量 | Forge 实测 | 原生对应与差异 |
|---|---|---|---|---|---|
| 长 Qwen 首层因果 GQA | 无投影权重 | FP32 Q/K/V 与输出 | FP32 分数、分母与分块输出 | 捕获结果与强制 Efficient SDPA 逐位相同 | CUDA 采用 TF32 补偿乘积，Vulkan 以 FP16 协作矩阵配合二次幂缩放模拟。A23 的 1406976 个输出分别有 0、2 个值不同 |
| 512×384 串行 DiT 方阵投影 | FP16 | FP16 乘数，模型边界舍入 FP16 | FP32 | 本机 M=768、K=N=2048 没有分段 | CUDA 混合模式 M 为 384、768、1536 时使用无工作空间 cuBLASLt，Vulkan 用完整 K 归约 |

用 Forge 解释器运行 `python -I -B tools/check_text_sdpa.py --gpu --sweep`，从独立转储读取首层 Q/K/V。A23 的完整 687 行和 14 个 64 至 513 行的前缀与指定 Efficient SDPA 的结果逐位一致。前缀复用固定输入，仅验证算子。原始 JSON 存于 `artifacts/mp/check-text-a23.json`。短文本和 Precise 保留独立路径。此处的 64 行分界不适用于不同头数、精度或注意力后端。

## SM89 上 Forge 缺省 SageAttention 2 的采集与量化验证

在 RTX 4080 SUPER 上，`artifacts/mp-forge/sage-sm89-01` 记录了 Forge Neo 2.34 的一次完整自由采样。Python 3.13.11、PyTorch 2.10.0+cu130、SageAttention `2.2.0+cu130torch2.10.0andhigher.post6`。本机 `sageattention/core.py` 按 `torch.version.cuda` 读取 13.0，在 SM89 选择 `pv_accum_dtype="fp32+fp16"`。运行日志 `artifacts/mp/sage-sm89-01.log` 显示 Forge 启用 SageAttention 2。实际调用来自 DiT 的 `attention_sage`。Qwen 和 Wan VAE 分别走 `attention_pytorch` 和 `pytorch_attention_vae`。

采集使用 `anima-base-v1.0.safetensors`、`qwen_3_06b_base.safetensors` 和 `qwen_image_vae.safetensors`，采用工具默认的湖边木屋提示和负面词，不加载 LoRA。单图 512×512，CPU seed 1234，DPM++ 2M / Normal，12 步，CFG 4，shift 1。正负条件合批，两个注意力调用的批次顺序都为 `[1,0]`，即先负后正。带采集的完整轨迹与既有 `artifacts/mp-forge/default` **55 个节点逐字节相同**。解码 RGB 的 SHA256 为 `d4e8da1a9abc01400bade109218436438cbc37fb57b4bdf54bd70f3cc607f6e9`。

### 首步第 0 块的实测输入与输出

[`--sage` 开关](../tools/forge_precision.py)在隔离进程内观察 Sage 入口、Torch Dispatch 以及就地写入的内核输出。自注意力与交叉注意力都调用 `sageattention_qattn_sm89.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.default`，无掩码。`tensor_layout, is_causal, qk_quant_gran, sm_scale, return_lse` 的实参依次为 `[1, 0, 3, 0.08838834764831845, 0]`，对应 HND、非因果、按线程量化、缩放 1/√128、关闭 LSE 返回。V 量化参数 `kv_len, scale_max, tensor_layout` 分别为 `[1024, 2.25, 1]` 和 `[512, 2.25, 1]`。

常规 55 节点沿用小端 FP32 文件。新增的 `diag/sage/self` 与 `diag/sage/cross` 各有 13 个 `.bin` 文件，按下表形状连续保存原始小端位模式。原始设备步幅、字节数、每个文件的 SHA256、Sage 源文件摘要及调用参数见 `diag/sage/manifest.json`，本次清单 SHA256 为 `1385bd84561758b2cede8ac6f5695bd18dc8df2b8320b20905d5b41e95cdd597`。

| 文件名省略 `.bin` | 类型 | 自注意力形状 | 交叉注意力形状 |
|---|---|---|---|
| `q`、`out` | BF16 | 2×16×1024×128 | 2×16×1024×128 |
| `k`、`v`、`k_smooth` | BF16 | 2×16×1024×128 | 2×16×512×128 |
| `k_mean` | BF16 | 2×16×1×128 | 2×16×1×128 |
| `q_int8` | INT8 | 2×16×1024×128 | 2×16×1024×128 |
| `k_int8` | INT8 | 2×16×1024×128 | 2×16×512×128 |
| `q_scale` | FP32 | 2×16×256 | 2×16×256 |
| `k_scale` | FP32 | 2×16×64 | 2×16×32 |
| `v_permuted` | BF16 | 2×16×128×1024 | 2×16×128×512 |
| `v_fp8` | E4M3FN | 2×16×128×1024 | 2×16×128×512 |
| `v_scale` | FP32 | 2×16×128 | 2×16×128 |

### 固定输入量化结果

K 按序列取每头、每通道的均值，均值和减法结果分别舍入 BF16。Q 在每 32 行内按 `row % 8` 分成 8 组，K 在每 64 行内按 `(row % 8) / 2` 整除分成 4 组。组内跨 128 通道取绝对值最大值。FP32 的 `fmaf(amax, 1.f/127.f, 1.e-7f)` 复现全部 Q/K 缩放值。先做除法再加常数，自注意力 Q、K 分别有 2436、692 个缩放值不同，交叉注意力分别有 3120、75 个不同。除以缩放值后按符号加减 0.5，再向零截断得到 INT8。

V 沿序列转置至末维，每 16 个位置依次读取 `[0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15]`。每通道记录的缩放值与 `amax × FP32(1/2.25)` 全等。直接除以 2.25 时，自注意力和交叉注意力分别有 378 和 437 项不同。[CUDA V 量化实现](../crates/anima-cuda/src/sage/v.rs)分别计算两个近似倒数，写出缩放值时乘 2.25 的倒数，量化乘数则取 `2.25 × rcp.approx.ftz.f32(amax)`，最终用 `cvt.rn.satfinite.e4m3x2.f32` 打包。CPU 探针检查置换、缩放值与文件摘要，FP8 位模式由设备实验独立核验。

[Rust CUDA 固定输入探针](../crates/anima-cuda/examples/check_sage/main.rs)在提交 `51574d3` 以两组真实 BF16 Q/K/V 为输入，在 SM89 上重新计算量化数据。下表为 `artifacts/mp/sage3.log` 中逐字节比较的不同元素数和总元素数。只覆盖这两种形状的量化阶段，未据此判定注意力输出、整网质量或运行速度。

| 节点 | 自注意力 | 交叉注意力 |
|---|---|---|
| `k_mean` | 0 / 4096 | 0 / 4096 |
| `k_smooth` | 0 / 4194304 | 0 / 2097152 |
| `q_scale` | 0 / 8192 | 0 / 8192 |
| `k_scale` | 0 / 2048 | 0 / 1024 |
| `v_scale` | 0 / 4096 | 0 / 4096 |
| `q_int8` | 0 / 4194304 | 0 / 4194304 |
| `k_int8` | 0 / 4194304 | 0 / 2097152 |
| `v_fp8` | 0 / 4194304 | 0 / 2097152 |

### 复现采集和核验

从仓库根目录运行。下例使用既有 `default` 作为独立基线。若尚无该目录，先按上文生成同配置的缺省参考，并将 `$baseline` 指向其目录。[`probe_sage.py`](../tools/probe_sage.py) 的离线检查还把正向分支的两组 Q/K/V 和输出与对应的常规逐层记录逐位比较。Rust 示例会随当前版本增加其他检查，表中只列出 `sage3.log` 实际记录的项目。

```powershell
$root = 'G:\sd-webui-forge-neo-aki-v1'
$forge = Join-Path $root 'sd-webui-forge-classic'
$py = Join-Path $root 'python\python.exe'
$baseline = 'artifacts/mp-forge/default'
$capture = Join-Path 'artifacts/mp-forge' ("sage-sm89-" + (New-Guid))
& $py -I -B tools/forge_precision.py --forge $forge --out $capture --profile default --sage
& $py -I -B tools/check_forge_precision.py --shift 1 $capture
& $py -I -B tools/probe_sage.py $capture --baseline $baseline --quant
cargo run --release -p anima-cuda --example check_sage -- (Join-Path $capture 'diag/sage')
```

### 首块的原生计算

[原生 Sage 模块](../crates/anima-cuda/src/sage/mod.rs)使用稳定 Rust 生成 PTX 8.7，由 CUDA Driver 在 SM89 上加载。探针读入真实 Q/K/V 后在 GPU 上生成全部量化缓冲。期望输出只在回读后比较。QK 用 16×8×32 有符号 INT8 矩阵乘加和 INT32 累加器。每个 warp 负责 16 个查询，按每块 64 个键顺序处理。四个 warp 用共享内存复用 K/V 块，无完整注意力矩阵。每行分母用量化前的 FP32 指数值。每个线程先将相邻两项和间隔八键的两项依序相加，然后加入跨块分母，全部键处理完才进行两次 XOR 归约。更新行最大值时用 FP32 乘加减去 8.807。PV 使用 E4M3 乘数，两次 32 项矩阵乘加使用 FP16 累加，再合入 FP32 运行和。

`artifacts/mp/sage5.log` 中最初自注意力有 288 个 BF16 输出不一致，交叉注意力有 22 个。改为前序键块先合并 Q/K 缩放与 softmax 系数，最后两块先把 Q/K 缩放乘到点积，再做指数前的乘加。结合上述分母归约，`sage7.log` 中两组各 4194304 个输出均与 Forge 一致。使用默认配置和 512² 首块的两份实测输入。首轮要求 SM89、两条 CFG 分支、1024 行 Q 和 1024 或 512 行 K。当时仅完成固定输入探针。后续全步骤的独立采样还发现了另一处 K 均值差异。

## S15 的批次与长度复验

从缺省配置实际首块的 HND 捕获截取前缀。单样本取正分支，两样本按 Forge 负正顺序。矩形输入在 K 大于 512 时三个操作数都取自自注意力捕获。每组还原 NHD 物理步幅，用原版 SageAttention 重新计算，核对无钩子与挂钩返回值，并记录 13 个原始张量。62 组共 1,451,937,024 字节。B 为 1、2，M 为 16、64、128、768、1024，K 为 64、128、512、687、781、1024，另测两组 M=K=1008。

Rust 在分配时向上对齐 Q 到 128 行、K/V 到 64 行。仅屏蔽超出真实长度的键。保留原有补到 512 的条件和分母贡献。S14 全部最终输出相同，但 1008 行的两组 K 均值分别有 1、2 个 BF16 值不同，中心化后分别有 31、62 个。Forge 先将 1/K 舍入至 FP32 再乘求和结果。直接除在一处得到 0xa5b08000，乘舍入后的倒数得到 0xa5b08001，两者位于不同 BF16 舍入区间。S15 的 62 组均值、中心化结果、三组缩放、INT8 Q/K、FP8 V 和 BF16 输出均逐位一致。[保留两轮差异计数](benchmark/sage-shapes.csv)。固定输入不验证自由采样或更长序列。

原始数据在本机 `artifacts/mp/large/shapes-1` 和 `artifacts/mp/sage-cases-{14,15}`。[验证工具](../tools/check_sage_shapes.py)要求完整的 62 组，校验输入前缀及 806 个文件的哈希、形状、数据类型、步幅和有限性。实卡阶段按组串行启动 Rust 探针，每组 9 个节点都要满足元素数正确且逐位差异为零。复跑时使用新目录。

~~~powershell
$shapes = Join-Path 'artifacts' ("shapes-" + (New-Guid))
& $py -I -B tools/sage_shapes.py $capture --out $shapes
cargo build --release -p anima-cuda --example check_sage
& $py -I -B tools/check_sage_shapes.py $shapes --probe target/release/examples/check_sage.exe --out (Join-Path 'artifacts' ("check-" + (New-Guid)))
~~~

## 全步骤的 BF16 证据

首步的固定输入通过后，历史探针在 DPM++ 2M / Normal 第 3 步的第 7 块首次出现分叉。实测 Q/K/V 全同，负条件自注意力的 4096 个合批 K 均值中只有一个不同。原值为 `0xbcaf`，参考为 `0xbcb0`，最终造成输出投影前 35 个 BF16 值不同。修复后的 [K 均值内核](../crates/anima-cuda/src/sage/qk.rs)对 1024 键使用单独的 `mean_k_1024` 归约树，并在 FP32 求和后乘已舍入的倒数。

历史提交 `ebf553a` 的 DPM++ 2M、Euler、Euler A 三组自由采样均通过原有 55 个节点，各有 53 个节点逐字节一致。差异限于 VAE 和 RGB。DPM++ 2M 每步可直接比对 34 份双分支转储，共 408 份逐位一致。失败案例和复现命令见[历史验证报告](sage-validation.md)。

A46（`3cef395`）的 CUDA CLI 显式启用 Sage，在相同标准版、512²、12 步、seed 1234、合批 CFG 4、shift 1、无 LoRA 的三组自由采样中，**165/165 个节点逐字节一致**。同一 DPM++ 2M 末步 latent 的独立解码对照也匹配全部 88 个实际节点和 29 个归一化回放。[A39 至 A46 对照](sage-vae.md)记录了卷积、空间 SDPA、输出头和归约顺序引起的差异。以上节点匹配不能证明不同输入下每个内部累加和舍入均相同。A47 的[自动选择验证](numerical-validation.md)使用 `tools/sage_matrix.py --attention auto`，复测时应保存每张图的最终精度计划。

| Forge 附加采集选项 | 张量与校验方式 |
|---|---|
| `--block-inputs` | [首块检查](../tools/check_block_inputs.py)校验 `diag/block` 的 81 份实际双分支数据和 52 处旧诊断。与 `--sage` 合用时另核验自注意力、交叉注意力的 Q/K/V 和输出 |
| `--trace-dit` | [轨迹检查](../tools/check_dit_trace.py)逐步验证前一步 latent 的舍入、条件、时间、所有块输出及最终投影解包。标准版 12 步每步 36 份，共 432 份。比历史 Rust 转储每步多 `context` 和 `final_layer` |
| `--trace-dit --inspect-dit 3:7` | 步号从 1、块号从 0 开始。额外检查该块 81 份数据及与前一块的衔接。[单块重放](../tools/replay_sage_block.py)从指定块读取两分支 Q/K/V 和 `output_proj.in`，核对原始位及源清单哈希。独立 `--sage` 参考提供安装版本和内核参数 |
## A51 40 层预览版与社区版

本机 Forge 在 512²、12 步、合批 CFG 4、Shift 1、无 LoRA、DPM++ 2M Normal 下实际加载 2.9B preview v1 和 Silvermoon v2329B。两者的 DiT、文本与 VAE 分支各自统计 2,786,883,584、730,713,600 和 126,892,531 个 BF16 参数。运行报告的注意力入口依次为 `attention_sage`、`attention_pytorch` 和 `pytorch_attention_vae`。两个新目录的层钩子与原先 28 层使用相同的 BF16 输入输出边界，Qwen 与语言适配器的 FP32 运算独立于文件存储类型。40 层的额外位置数据由 Forge 重建，不作为参数相乘。

| 文件 | SHA256 | 独立参考 |
|---|---|---|
| Anima-2.9B-preview-v1.safetensors | `0b3020d1b906155f7eb30667622723e87160632c8c7a5f1c93bdce685f2a346d` | `bf16-29b-01` |
| silvermoonmixAnimaEvolved_v2329B_bf16.safetensors | `3ecc8aa43b2a065f69f9499f8874dff27fc8699725b210671c454e97079dfa46` | `bf16-community-01` |

A51 用显式 `--attention sage` 运行。Rust 依照完整的权重目录构造每请求 K/V 缓存和执行层数，`--prediction` 也执行至最后一层。每个模型的固定首步 109 项比位全部一致，独立自由采样各有 67 项逐字节一致，包括 40 层、正负预测、12 步 latent、VAE、RGB。原始记录为 `artifacts/mp/predict-{29b,community}-01.log` 及 `artifacts/mp/large/sage-matrix-a51-40`。未将固定输入用于自由采样。
## A56 默认 BF16 下的离线 LoRA

开发脚本在只读 Forge 外以 `-I -B` 运行 `tools/forge_precision.py --profile default --solver dpmpp-2m --block-inputs --dispatch`。单项为 jinchi_style_anima_v1（FP16，秩 32，强度 0.6），双项继续按顺序应用 BlueArchiveStyleB1（BF16，秩 48，强度 0.35）。四份独立采集位于 `artifacts/mp/large/bf16-{lora,multi,29b-lora,29b-multi}-01`。采集前后按同一顺序校验文件 SHA256。仅采集首块十个实际投影的合并权重用于隔离算子对照，自由采样程序只读取原始模型与适配器。

| 阶段 | 输入与临时量 | 输出 | 实测与实现 |
|---|---|---|---|
| 补丁目标 | 稠密 BF16 底模 | 命中矩阵复制到 FP16 | SM89 全量加载，四次 online_lora 都为 false。Forge 的 patcher 在转换回模型类型之前调用 merge_lora_to_weight |
| 增量 | 文件中的因子先升 FP32，mm 与缩放均为 FP32 | FP16 增量 | Dispatch 记录 aten.mm 和 aten.mul。Rust 以原始精度保留因子，按秩累加并在缩放后舍入 |
| 权重更新 | 每个适配器按请求顺序加回 FP16 临时权重 | 最终一次转 BF16 | 28/40 层各 280/400 个合并目标。双项增加 mm 次数，目标数不变。模块入口观测到首块全部十个权重为 BF16 |
| 投影缓存 | 命中项用合并值，未命中项直接取 BF16 原值 | BF16 单投影与拼接自注意力 QKV | 按引擎保存不可变派生权重，切换时废弃旧投影和跨注意力缓存，见[资源成本](architecture.md) |

独立算子对照可在 `tools/test-hardware.ps1` 的环境下用 `ANIMA_MERGE_REFERENCES` 提供一个或多个绝对采集路径（Windows 用分号分隔），运行 `cargo test --release -p anima-model --lib merge::tests::native_projection -- --ignored --nocapture`。每组 62,914,560 个 BF16 值，共 251,658,240 个值逐位一致。日志为 `artifacts/mp/fixed-bf16-*-a56.log`。

v56 CUDA Auto 自由采样使用独立 CPU 种子 1234、512²、DPM++ 2M Normal、12 步、CFG 4、Shift 1。四组 55、55、67、67 个节点全部逐字节一致，包括 48 步 latent。日志 `artifacts/mp/lora-sage-a56.log`，完整轨迹 `E:/AnimaRust-artifacts/2027-01-01-lora-sage-a56`。单次离线合并计时为 3.212、4.293、4.675、6.493 秒，独立采集只代表一次冷加载，不能当作热切换时间。在线 LoRA、文本或适配器分支、量化、低显存不使用这套 Sage 合并规则。
## A61 秩 8 离线合并的两种归约

真实 BF16 LoRA 同时覆盖 280 个 DiT 和 196 个 Qwen 矩阵。用标准模型、强度 0.8、512² 湖景、种子 1234、合批 CFG 4、Shift 1、DPM++ 2M Normal 12 步采集独立显式 FP16 参考。按顺序累加八个乘积时，Qwen 的 440,401,920 个临时 FP16 权重中只有四个不同，但两端第 11、12 步 latent 均超限。相同提示去掉 LoRA 后文本和去噪轨迹逐字节一致。

在隔离参考上加入 `--trace-text --dispatch` 导出全部 Qwen 投影、各层输出、每种形状首个 FP32 mm 的两个输入与未缩放结果。原始参考 `artifacts/mp/large/fp16-textmix-01` 与两次诊断采集 `fp16-textmix-probe-02`、`fp16-textmix-probe-03` 的常规 55 个节点全部逐字节一致。首次投影偏差位于零基第 8 层 q_proj 第 717 列，18 个词元中有 14 个相差至多 2.38419e-7。对应权重 [717,921] 从参考的 0.00026416778564453125 变成 0.0002644062042236328。分组结果刚好跨越 FP16 舍入边界。

用 [独立矩阵探针](../tools/lora_reduction.py) 在相同 GPU、Torch 版本与 TF32 关闭条件下测试每个 K 位置三元组。放入两个相反的大数和 1，改变 1 的位置，先合并两个大数才能保留 1。以此恢复加法次序，再将原始输入按该顺序重算，逐位比较真实 FP32 乘积。按 M、K、N 计，只有 2048×8×1024 和 1024×8×2048 需要连续三项、三项、两项分别求和，再将三个部分从左至右相加。另六种实测形状按原顺序累加。不能只根据最终 FP16 权重判断分组。

[八组乘积](benchmark/lora-rank8-a61.csv)共 49,283,072 个 FP32 元素，原顺序在两个特殊形状分别差 10,660 和 11,927 个。调整后重放全部相同，原始结果在 `artifacts/mp/lora-tree-01.json`。设 `ANIMA_RANK8_TRACE` 为第三次采集的 diag 绝对目录，再运行 `merge::tests::native_projection`，Rust 独立固定输入验证两种形状的 4,194,304 个结果逐位一致。应用范围仅为混合离线合并的这两个秩 8 形状。Precise 及在线低秩增量不改变。

## 大分辨率的 K 均值归约

A63 在 RTX 4080 SUPER 上用本地 SageAttention 2.2.0 重新采集长度 2304、3952、4096 的 self 和 cross。批次 2、16 头、128 通道。交叉注意力的 K/V 保留 512 行。工具 [sage_large_shapes.py](../tools/sage_large_shapes.py) 在每个 CFG 分支内重排首块的完整 BF16 向量，数值未修改。比对包括未经拦截、拦截及直接调用融合算子的三份 Sage 输出。该测试只构造固定输入，不代表大图自由生成。

本机 Torch 2.10.0 的 `ATen/native/cuda/Reduce.cuh` 按四通道向量和 128 线程块分配。此形状有 32 组输出，目标 960 个块。沿序列拆成 30 个逻辑 CTA，每个 CTA 包含四个 warp。Rust 生成的 PTX 在单个物理线程块中负责 32 个通道。逻辑 CTA 编号 p 的 warp y 从行 `4*p+y` 起，四路 FP32 部分和分别加上间隔 120 的行，每轮跨 480 行。各路顺序合并后，warp 间按 `(0+2)+(1+3)` 求和。随后按 p 对 4 的余数分组串加，再作一次相同的二叉归约。最后乘 FP32 倒数并就近舍入至 BF16。末尾读操作仅在行号有效时执行，所有线程仍参与同步。1024 行的归约保留 16 个逻辑 CTA。此处的 30 路仅适用于实测设备和指定形状。

| 自注意力行数 | A62 K 均值差异字数 | A62 平滑差异字数 | A63 九项差异元素总数 |
|---|---:|---:|---:|
| 2304 | 1 | 0 | 0 |
| 3952 | 2 | 1409 | 0 |
| 4096 | 1 | 802 | 0 |

A62 的三组 cross 均一致。三组 self 最终输出也都一致，单看输出会漏掉中间差异。A63 共 54 项、315,991,296 个被检查元素逐位一致，含各自有效量化数据和按内核存储布局产生的缩放因子、V 填充。原始记录见 `artifacts/mp/large/sage-large-a63/{ref,check-a62,check-a63}`。参考报告 SHA256 为 `ec8058fc49d3c324393956a3d2d3502cc145c8f2bc51f001b9828df38b3a63b0`。

```powershell
& $py -I -B tools/sage_large_shapes.py capture artifacts/mp-forge/sage-sm89-01 --out "$fresh/ref"
& $py -I -B tools/sage_large_shapes.py verify "$fresh/ref"
& $py -I -B tools/sage_large_shapes.py check "$fresh/ref" --probe $probe --out "$fresh/check"
```

A63 的同一探针另重跑 62 组历史形状，558 项全部逐位一致。原始报告位于 `artifacts/mp/large/sage-cases-a63/report.json`。

## 大尺寸单帧 VAE 分条

在 SM89 上，两个方向的 15808 行注意力均保留 BF16 输入、FP32 在线 softmax 和累加。两份实际 Forge 记录分别有 105 次二维卷积。相同权重及输入输出类型下，不同高度的 cuDNN 调用仍可能采用不同通道归约。独立固定输入重放证实，块 8 至 10 的前两条与最后一条分别由 C64、C32 逐位复现，必须为第二次卷积保留各自的重叠行。这里的 C64/C32 表示通道遍历次序，不能由此推断 cuDNN 内核的私有实现。详见[逐层证据与失败样本](sage-vae.md)。

## SM89 大图 V 通道复核

A71 仅调整 V 的读取、归约分工和写入布局。Forge 对应的 BF16 有限值绝对最大值、两条独立的 FP32 近似倒数、E4M3 成对舍入、16 行置换与 64 行对齐不变。3952 行末尾的 16 行无效补零不参与键的 softmax。[固定输入与自由采样](sage-validation.md)分别核对原始 FP8 位和最终 RGB。
