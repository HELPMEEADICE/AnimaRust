# 本机 Forge Neo 的混合精度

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
| 本轮原生实现 | 尚无整网 BF16 + Sage 路径 | Auto 对齐目标，实际差异按日志及下表核查 |

实测的标准版 SafeTensors 文件头中，DiT 有 1,956,405,248 个 BF16 参数，适配器有 134,663,680 个 BF16 参数。`backend/loader.py::process_anima` 把适配器交给文本侧。Qwen 独立文件有 596,049,920 个 BF16 参数，VAE 文件有 126,892,531 个 BF16 参数。显式 FP16 对照加载后文本有 542,232,064 个 FP16 参数和 188,481,536 个 BF16 参数，后者由 151936×1024 和 32128×1024 两张表组成。两套模式都观察到 FP32 的词嵌入输出及 FP32 的文本线性层输入。只查看参数总数或模型文件头会误判实际计算。

## 逐层精度映射

下表专指标准版、单帧、无 LoRA、512²、短提示。为缩短表格，B 表示 BF16，H 表示 FP16，F 表示 FP32，D 表示缺省为 B、对照为 H，R 表示缺省为 B、对照为 F。I/O 取自实际 Tensor。累加列中“推断”由符号、源码或开关支持，未直接读取 GPU 寄存器。临时张量只列可观察或可由源码确定的部分。原生实现列用于解释差异，数值通过还须独立运行完整差分。

| 节点 | 加载权重 | 输入→输出 | 累加、临时值 | 实测 Forge 实现 | AnimaRust Auto 对照与验证边界 |
|---|---|---|---|---|---|
| Qwen 词嵌入、T5 词嵌入 | B | 整数→F | 选行、转 F | `_comfy.py` 与 `llm_adapter.embed` | 按行读取，ID 要求完全相等 |
| Qwen 28 层、adapter 6 层投影 | D | F→F | 权重转 F，F 累加 | `aten.linear`、`ampere_sgemm` | 稠密文本 `TextGemm` 使用 F，量化和合并权重另验 |
| Qwen RMSNorm、RoPE | D | F→F | F 平方和与旋转表 | `aten.rms_norm`、`comfy_kitchen.apply_rope_split_half` | F，16/8 分头，旋转底数 10⁶ |
| Qwen GQA | — | F→F | F mask、logits、softmax 和输出 | 掩码 SDPA，短序列观测到两个 `gemmSN` 和 `softmax_warp_forward<float,float,float>` | 专用因果归约，长提示需单独检验 |
| Qwen SwiGLU、残差 | D | F→F | F SiLU、逐项乘加 | `llama.py::TransformerBlock` | F 激活，矩阵输入维持 F |
| Adapter RMSNorm、RoPE、GELU | D | F→F | F 三角函数、乘积、残差 | `anima.py::TransformerBlock`、`aten.addcmul` | F 旋转与激活 |
| Adapter 自注意力、交叉注意力 | — | F→F | F 统计，SM80 快速 FP32 乘积 | `fmha_cutlassF_f32_aligned_64x64_rf_sm80` | 在设备支持时使用[补偿乘积](sdpa.md)，与普通 SGEMM 的 TF32 许可独立 |
| 条件加权与补齐 | — | F→F→D | F 权重、填零至至少 512 | `anima_engine.py::_preprocess`，KModel 再转 D | 仅 T5 输出加权，零键参与 softmax |
| 噪声、latent、sigma | — | F→F | F 历史状态 | CPU 生成噪声，GPU 采样 | Rust 独立 CPU RNG 与积分器，逐步比对 |
| 输入 patch、时间投影 | D | D→D | 正余弦 F，转 D 后做投影和时间 RMSNorm | `x_embedder`、`t_embedder`、`t_embedding_norm` | H 乘数，F 累加，时间向量在投影前舍入 |
| 调制、SiLU、gate | D | D→D | D 局部投影加共享投影，D 的 `1 + scale` | 合并 CFG 首块用 WMMA，串行为 GEMV | 原生共享时间和调制，须按 CFG 形态重测 |
| AdaLN、块残差 | — | R→R | 层归一化 F 统计，`addcmul` 后转 D 送入分支 | H 对照在第一个块前显式 `.float()`，B 缺省除法和输出回 B | 原生 F 残差，H 的调制舍入位置见下 |
| DiT Q/K/V、MLP、输出投影 | D | D→D | Tensor Core F 累加，B 分段归约精度未锁定 | `cutlass_80_tensorop_*_s16816gemm`、`ampere_*_s1688gemm` | H 乘数、F 累加，部分中间存储为 F |
| DiT 自注意力 RMS + RoPE | D | D→D | 频率指数、幂和倒数 H，位置和三角表 F | `comfy_kitchen.rms_rope_split_half`，44/42/42 | 融合 F 统计和旋转，H 舍入 |
| DiT 交叉 Q/K 归一化 | D | D→D | RMSNorm 统计 F，输出 D | `aten.rms_norm` | F 统计后转 H，核对权重舍入 |
| DiT 注意力，缺省 | — | B→B | Q/K 逐线程 INT8，V 为 E4M3FN，缩放 F，PV 为 F+H | `sageattention_qattn_sm89.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf` | 暂无此原生路径，不能报告同精度 |
| DiT 注意力，FP16 对照 | — | H→H | 64×64×128 分块，softmax 内部寄存器精度未直接证实 | `cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f16_knob_3_64x64x128_4x1x1_kernel0_0` | H 乘积、F 在线归约，归约及概率舍入仍需逐值核查 |
| GELU、末层 | D | D→D | R 在进入末层前转 D，LayerNorm 输出 D | `aten.gelu`、`FinalLayer` | H GEMM 与 GELU 边界，最终解包按 h,w,c |
| CFG、DPM++ 2M | — | D→F | 正负分别转 F 后计算 x₀，F 的差、比例、历史 | `k_model.py`、`sampling_function.py`、`k_diffusion/sampling.py` | 对照要区分先组合速度或先组合 x₀ 的舍入次序 |
| Wan 反归一化与卷积 | D | F→D→D | Wan21 逐通道 F，cuDNN 隐式 GEMM F 累加 | 单帧因果核取最后切片，`aten.conv2d` 和 `xmma_fprop_implicit_gemm` | H 分块 im2col 与 GPU GEMM，卷积顺序和偏置舍入存在差异 |
| Wan 归一化、SiLU、上采样 | D | D→D | `linalg_vector_norm` 输出 D，归一化后乘 √C 和 gamma | `RMS_norm`、`nearest-exact`，无 GroupNorm | 原生 F 归约、H 边界，不能假设逐位一致 |
| Wan 注意力 | D | D→D | QKV 卷积输出 D，头宽 384 | `fmha_cutlassF_{bf16,f16}_aligned_32x128_gmem_sm80` | 原生保留 F 注意力，单列局部升精度 |
| Wan 输出、像素 | — | D→F→U8 | F 裁剪、缩放 | `processing.py` 的 `astype(np.uint8)` 截断 | Auto 按完整 Forge 比较，Precise 按历史参考的 ties-to-even |

缺省配置的 matmul TF32 关闭与 cuDNN TF32 许可开启同时存在，观察到的主要卷积为 BF16 Tensor Core，不能由许可开关推导某个算子使用 TF32。对照配置的 cuDNN 注意力为封闭内核，未通过符号确定全部累加、softmax 行和及其内部舍入细节。分析器记录了实际发射的内核，未获得 Tensor Core 利用率、占用率等硬件计数器。

## 固定输入与运行配置复核

- 从 `fp16-serial/diag` 独立读取 Qwen 和 adapter 第一层 Q 投影的输入、输出和加载后权重。Qwen 中 29,696 个输入有 29,685 个无法精确表示为 H。CPU SGEMM 重算相对 RMSE 为 2.49×10⁻⁷，先把输入舍入到 H 则为 1.23×10⁻⁴。adapter 对应为 2.19×10⁻⁷ 和 1.69×10⁻⁴。两个投影的原文件 B 权重中分别有 324 和 221 个元素变化，B→H→F 与加载值全部一致。第一块自注意力 Q/K 归一化权重也分别有 66 和 64 个元素在转 H 时变化。
- FP16 串行配置，第一块的自注意力 AdaLN 输入与输出各有 2,097,152 个元素。局部投影加全局投影后舍入 H，`1+scale` 再舍入 H，按 F 分开做乘法与加法，末尾舍入 H，全量一致。省略第二次 H 舍入有 3,771 个值不同，模拟 FMA 则有 123 个值不同。此测试只用于解释舍入位置。
- 对照配置 DPM++ 2M，合并 CFG 每步实际为 `[1,0]` 即负、正。串行每步为 `[0]`、`[1]`。两个运行的词元、条件、噪声、输入 patch 一致，首个观测到的不同点是时间嵌入 `linear_1` 的 48 个值。第一块自注意力调制的两个线性层分别相差 7 和 698 个值。首步正向预测相对 RMSE 为 0.000453，末步 latent 为 **0.035927**，已超过 0.02。不能用合并 CFG 的参考验收串行路径。
- 5 组共 3,932,160 个通道的 RGB 与 `floor((clamp(vae,-1,1)+1)*127.5)` 完全相同。仅 FP16 合并 DPM++ 2M 就有 385,167 个通道与 ties-to-even 不同。
- SM89 上 SageAttention 的 Q/K 逐线程量化、V 的 E4M3FN 缓冲和 F 缩放表均由 Dispatch 记录。安装包 `sageattention/core.py` 按架构和 CUDA 版本分派，SM75 走独立 Triton 分支，SM80/86 的 PV 操作数为 H，SM89 根据版本选择 F+F 或 F+H。仅 SM89 的本次 F+H 分支经过实卡检查。

## 复现完整参考

选用新的输出目录。原安装只读，工具在输出树复制必要代码，禁写字节码，禁用额外扩展和下载。权重沿用原路径。工具不替换网络层、不改变预测、不回灌参考中间值，所有逐层文件保持小端 FP32。打开 profiler 或导出后耗时不可作为性能数据。

```powershell
$root = 'G:\sd-webui-forge-neo-aki-v1'
$forge = Join-Path $root 'sd-webui-forge-classic'
$py = Join-Path $root 'python\python.exe'
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-default --dispatch --kernels
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-fp16 --profile fp16 --dispatch --kernels
& $py -I -B tools/forge_precision.py --forge $forge --out artifacts/new-serial --profile fp16 --serial --dispatch --kernels
& $py -I -B tools/check_forge_precision.py artifacts/new-default
& $py -I -B tools/check_forge_precision.py --diagnose artifacts/new-fp16 artifacts/new-serial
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
