# Auto 自由采样逐层矩阵

**16 次真实出图中，3 次通过全部节点。** 显式 FP16 的 Euler 两端通过，Euler A 仅 CUDA 通过。DPM++ 2M 的三种标准版配置、Vulkan Euler A 和全部量化对照均有失败。共 904 个节点，284 个超限，88 个逐字节相同。全部用例的正负词元和初始噪声逐字节相同，独立重算的时间网格和随机流也完全相同。不得据此宣称 Auto 已通过发布验收。

本次使用 `artifacts/mp-matrix-v5`。在 RTX 4080 SUPER 上，Rust 进程以 `--precision auto --memory high` 单图生成，双方各自用 CPU 种子 1234 抽样，512×512、12 步、CFG 4、shift 1。各组使用 Forge 记录的完整正负提示、相同的原始模型文件路径和 LoRA 配置。程序 `artifacts/mp/v5.exe` 的 SHA256 为 `67eea3f9faa4223ae72a6c720c4068dac17f52505168e1dc7a7254da88897a7d`。这是有逐层转储的数值实验。无转储的[整图计时](precision-benchmark.md)使用另一版程序。

## 测量边界

- [Forge 参考](forge-precision.md)由隔离副本实际调用 `process_images` 导出。目录在 `artifacts/mp-forge`。五组 `fp16*` 使用显式 FP16 与 PyTorch 注意力。三个量化样本采用本机 Forge 默认设置，DiT 外部张量为 BF16，注意力实际调用 SageAttention。Rust Auto 使用 FP16 DiT 乘数和 FP32 在线 softmax。两类参考分别列出，均不用于证明算子精度完全相同。
- [对照工具](../tools/mixed_matrix.py)先用 [CPU 检查](../tools/check_forge_precision.py)确认参考的完整节点集、有限值、时间步、CFG 顺序、随机流、VAE 与 PNG。再由[原生采样器示例](../crates/anima-sampler/examples/benchmark_inputs.rs)独立重算时间网格和所有随机抽样。Rust 生成进程没有接收参考目录、噪声、祖先增量、latent 或预测。CLI 记录的种子、后端、精度模式、CFG 批量和步数逐一核对。
- [逐层比较](../tools/compare.py)读取生成结果，对每个导出节点使用[原有阈值](../tools/fp16-flow.json)，并复读 PNG 核对 RGB。每份轨迹含双路文本、词元和条件、噪声、首步的正向 RoPE、注意力和全部 Transformer 块、正负预测、每步 latent、VAE、RGB。标准版 55 节点，2.9B 为 67 节点。首个超限节点按参考导出顺序记录，可能有更早的微小差异。未通过时照常保留后续节点和其他后端结果。
- 默认 DPM++ 2M / Normal，例外为 Euler / Uniform 和 Euler A / Simple。除 `fp16-serial` 外均合批运行正负条件。LoRA 为 `jinchi_style_anima_v1.safetensors:0.6`，Forge 观察到 280 处离线合并。Rust 以 `--merge-lora` 非破坏性合并，匹配 280 处。

## 实测结果

[完整逐层 CSV](benchmark/mp-matrix-v5.csv)保留所有失败指标、阈值和位相同标记。下表第 11 步、末步和 VAE 均为相对 RMSE。首项指首个超限的参考节点，失败数以节点为单位。

| 显式 FP16 参考 | 后端 | 首项 | 失败数 | 第 11 步 | 末步 | VAE | PSNR dB | SSIM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | CUDA | step11 | 2 | 0.023368 | 0.023336 | 0.048266 | 35.830 | 0.98875 |
| fp16 | Vulkan | step11 | 2 | 0.029190 | 0.029159 | 0.058266 | 34.209 | 0.98389 |
| fp16-euler | CUDA | 通过 | 0 | 0.005126 | 0.006062 | 0.044628 | 36.373 | 0.98034 |
| fp16-euler | Vulkan | 通过 | 0 | 0.003116 | 0.003665 | 0.032860 | 38.998 | 0.98789 |
| fp16-euler-a-v2 | CUDA | 通过 | 0 | 0.006242 | 0.006581 | 0.061420 | 34.132 | 0.96627 |
| fp16-euler-a-v2 | Vulkan | vae | 2 | 0.009682 | 0.010436 | 0.084771 | 31.346 | 0.94377 |
| fp16-serial | CUDA | step11 | 2 | 0.032243 | 0.032209 | 0.063364 | 33.472 | 0.98008 |
| fp16-serial | Vulkan | step11 | 2 | 0.030025 | 0.029991 | 0.057546 | 34.307 | 0.98230 |
| fp16-lora-v2 | CUDA | step11 | 2 | 0.032730 | 0.032701 | 0.054134 | 34.793 | 0.98500 |
| fp16-lora-v2 | Vulkan | step11 | 2 | 0.034096 | 0.034067 | 0.054879 | 34.672 | 0.98476 |

标准版 DPM++ 2M 合批的首步正向 RoPE 逐位相同，注意力相对 RMSE 约 0.0000104，正向预测约 0.00037。到第十步，CUDA 与 Vulkan 的相对 RMSE 分别为 0.01161、0.01389。两端均在第 11 步越过 0.02，末步仍超限。串行和单 LoRA 也都在第 11、12 步失败。Vulkan Euler A 的全部 latent 在限值内，VAE 和 RGB 超限，还需要对该组相同末步输入单测解码器。[已有固定输入 VAE 测试](vae-benchmark.md)使用的是 DPM++ 2M 的 latent。

| Forge 默认设置参考 | 后端 | 首项 | 失败数 | 第 11 步 | 末步 | VAE | PSNR dB | SSIM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| quant-fp8 | CUDA | rope | 41 | 0.223239 | 0.223170 | 0.362160 | 18.398 | 0.69329 |
| quant-fp8 | Vulkan | rope | 41 | 0.225441 | 0.225370 | 0.362198 | 18.400 | 0.69058 |
| quant-gguf | CUDA | rope | 43 | 0.229884 | 0.229840 | 0.366308 | 18.476 | 0.77350 |
| quant-gguf | Vulkan | rope | 43 | 0.229884 | 0.229840 | 0.366437 | 18.473 | 0.77383 |
| quant-int8 | CUDA | rope | 51 | 0.166542 | 0.166462 | 0.249238 | 21.008 | 0.76290 |
| quant-int8 | Vulkan | rope | 51 | 0.165325 | 0.165246 | 0.247931 | 21.053 | 0.76566 |

FP8 样本的 RoPE 余弦为 0.99998804，低于 0.99999。GGUF 与 INT8 的 RoPE 同时超出余弦和相对 RMSE 限值。六次测量的首层注意力相对 RMSE 在 0.06726 至 0.06887 之间。Forge FP8 样本中前两块仍使用 BF16，首个量化 Q 投影在 block2，不能单凭第一层偏差将其归因于 FP8 乘法。需要分别缩小外部张量类型、量化计算及注意力路径的差异。

## CFG 诊断

同一引擎内用合批轨迹作为基准，独立对串行轨迹做字节比较。两组来自 `fp16` 和 `fp16-serial`。三种引擎中，文本与初始噪声共九个导出节点相同，随后 46 个节点均有位差。下表列出各自相对 RMSE。这项检验用于判断 CFG 切换的敏感度。跨引擎验收始终按同一种 CFG 方式配对。

| 引擎 | RoPE | 第一步 | 第十步 | 第十一步 | 末步 |
|---|---:|---:|---:|---:|---:|
| Forge FP16 | 0.000421 | 0.000261 | 0.019169 | 0.035960 | 0.035927 |
| CUDA Auto | 0.000421 | 0.000258 | 0.013993 | 0.029668 | 0.029637 |
| Vulkan Auto | 0.000421 | 0.000258 | 0.017921 | 0.037555 | 0.037520 |

## 复现

```powershell
$py = 'G:/sd-webui-forge-neo-aki-v1/python/python.exe'
cargo build --release --locked -p anima-cli
cargo build --release --locked -p anima-sampler --example benchmark_inputs
& $py -I -B tools/test_mixed_matrix.py
& $py -I -B tools/mixed_matrix.py --out artifacts/new-mixed-matrix
```

默认跑八组和双后端。按需选择 `--cases core`、`--cases quant`，或指定一个或多个捕获目录名，例如 `--cases fp16 fp16-euler`。可用 `--devices cuda` 或 `--devices vulkan` 单测。使用其他参考根目录时指定 `--references`。每次需新输出目录，运行中逐组保存 `summary.jsonl`、`metrics.jsonl`、`metrics.csv`，子目录包含真实命令、运行记录、完整指标、所有转储和图像。任一组失败返回非零。

## 后续独立复测

每次为五组显式 FP16 配置各跑两个后端，全部重算 550 个节点。较早的量化参考、失败和原始图片仍在各自目录。以下结果使用相同阈值。

- [A8 逐层 CSV](benchmark/mp-matrix-v8.csv)对应 `artifacts/mp-matrix-v8`。采用每 64 列一个 tile、每条 lane 维护独立分母、最终合并并乘近似倒数的实现。双端无 LoRA 的首层自注意力输出均逐位相同。Euler 和 Euler A 的 4 条轨迹通过。DPM++ 2M 合批、串行和单 LoRA 仍在第 11、12 步超限。合批末步 CUDA 0.035266，Vulkan 0.030383。首层精确并不能保证整条轨迹误差收敛。
- [A9 逐层 CSV](benchmark/mp-matrix-v9.csv)对应 `artifacts/mp-matrix-v9`。Qwen 的 eager 旋转分别舍入两个乘积。标准合批 CUDA 的正负文本嵌入均与 Forge 逐位一致。但 adapter 后的条件仍有误差，CUDA Euler A 的 VAE、RGB 再次超限，PSNR 30.16 dB。Vulkan Euler A 和双端 Euler 通过，三组 DPM++ 2M 均从第 11 步超限。
- 对 A5 失败的 Euler A 单独使用 Forge 末步 latent，原生 Vulkan 的 VAE 相对 RMSE 0.008952，RGB PSNR 50.00 dB，SSIM 0.99826，详见 `artifacts/mp-vae-euler-a`。固定输入通过与完整样例失败须同时报告。

## A12 的固定形状和完整轨迹

[完整 550 节点 CSV](benchmark/mp-matrix-v12.csv) 对应 `artifacts/mp-matrix-v12`。12 步、512×512、标准模型，原生 CPU 随机源仅提供 seed。DPM++ 2M 使用 Normal。每项均解码、写盘、核验 PNG，每行每端 55 个节点。以下列出末步相对 RMSE 和 RGB PSNR，判定使用全部节点。

| Forge 显式 FP16 | CUDA 末步 | CUDA dB | Vulkan 末步 | Vulkan dB |
|---|---:|---:|---:|---:|
| DPM++ 2M 合批 | 0 | 60.89 | 0.034457 | 33.12 |
| DPM++ 2M 串行 | 0 | 60.84 | 0.033922 | 33.99 |
| Euler | 0 | 51.77 | 0.006645 | 36.26 |
| Euler A | 0 | 49.99 | 0.005547 | 34.78 |
| DPM++ 2M 单 LoRA | 0.033302 | 34.35 | 0.031649 | 34.69 |

CUDA 前四组各 53 项逐字节相同，包含全部 28 块和 12 步，剩余 VAE、RGB 均通过。Vulkan 两种 Euler 通过。其余四组第 11、12 步超限。单 LoRA 的差异从条件之后开始。A12 的测试不验证 BF16/SageAttention、量化、长提示、多尺寸或其他 GPU。
## A14 与 A15

A14 用已实测的 Vulkan 文本 FP32 分段更新替代逐列单累加器。两端的离线 LoRA 都先计算 FP32 矩阵增量，再乘系数，舍入到 FP16 并加回独立的 FP16 临时权重。多个适配器按请求顺序依次写回这份临时权重，原始模型保持只读。合并后的 DiT 继续使用打包的半精度 MLP。运行时低秩分支仍是另一条路径。

[完整 550 节点 CSV](benchmark/mp-matrix-v14.csv) 对应 `artifacts/mp-matrix-v14`。五组各两端，全部通过相同的原阈值。每组中 53 项逐字节相同，包含全部文本、条件、28 个块、正负预测和 12 个 latent。共计 530 项全等，20 项 VAE/RGB 通过误差阈值。数值列为完整 PNG 核验的 RGB PSNR，单位 dB。

| 配置 | CUDA | Vulkan |
|---|---:|---:|
| DPM++ 2M 合批 | 60.89 | 60.91 |
| DPM++ 2M 串行 | 60.84 | 60.76 |
| Euler | 51.77 | 51.75 |
| Euler A | 49.99 | 50.00 |
| DPM++ 2M 单 LoRA | 61.60 | 61.64 |

A15 在此基础上改进解码器。双端合批 DPM++ 2M [完整 110 节点](benchmark/mp-matrix-v15.csv) 都通过，另有[同一 latent 的独立复验](vae-benchmark.md)。这两轮都未更改 `tools/fp16-flow.json`。
## A16 至 A18

模型与双 LoRA 的独立参考保存在 `artifacts/mp-forge/{fp16-29b,fp16-community,fp16-multi}`，先通过 `check_forge_precision.py` 的 67、67 和 55 项核对。均为合批、原生随机数、12 步。具体 RGB 分数见[兼容矩阵](compatibility.md)。

- [A16 完整结果](benchmark/mp-matrix-v16.csv) 中 2.9B、社区模型两端通过。双 LoRA 均从第 11 步超限。CUDA 首块 Q 投影有 1586/2097152 个元素不同。第二个适配器是 rank 48 的 BF16 文件，首块 Q 投影中 down 的 17 个、up 的 494 个低幅值在转换到 FP16 时发生舍入。模型中的 BF16 文件与 LoRA 源矩阵有各自的计算路径。
- [A17 矩阵分块实验](benchmark/mp-matrix-v17.csv) 的 Vulkan 合批样例各 55 项均通过，与 A15 的全部 65 份张量文件同字节，含附加诊断。
- [A18 复测](benchmark/mp-matrix-v18.csv) 离线合并按源类型直接读取 FP32 因子，保留缩放前的低幅值。首层 Q 投影不再有差异，双端 110 项均通过，106 项逐字节一致。历史分支仍以半精度读取原来的因子。
## A20 至 A23 的长提示与非单位 Shift

两份隔离参考位于 `artifacts/mp-forge/long-fp16-3-{dpmpp-2m,euler-a}`。标准版，512×384，正向 Qwen 687 行、T5 781 行，串行 CFG 4，CPU 种子 9876，Shift 3，12 步。求解器使用 DPM++ 2M / Normal 和 Euler A / Simple。Rust 仅接收种子。参考采集同时检查训练网格、预测器和实际步骤，`tools/mixed_matrix.py` 核对独立的原生随机流。

- [A20 包](benchmark/mp-matrix-v20-long.csv) 四组均超限。CUDA 首块 Q 投影有 15139 个元素不同。[A21](benchmark/mp-matrix-v21.csv) 和 [A22](benchmark/mp-matrix-v22.csv) 将混合 DiT 的 M=768 方阵投影改成无拆分累加，首块 Q 全等，长提示仍超限。诊断模式 `ANIMA_TRACE_PROJECTIONS=1` 配合单图 `--dump` 额外导出首层正向文本、适配器及 DiT 投影，不用于计时。
- [A23](benchmark/mp-matrix-v23.csv) CUDA 两组各通过 55 项，其中 53 项逐字节一致，包括每一步 latent。另两项是 VAE 和 RGB。DPM++ 2M 和 Euler A 的 RGB PSNR 分别为 60.60 与 47.54 dB。Vulkan 仍从第 11 步和 VAE 开始超限，保留失败数据。固定输入的结果另见[精度映射](forge-precision.md)。
## A24 至 A31 的 Vulkan 长提示修复

[A24](benchmark/mp-matrix-v24.csv) 给长适配器切换到补偿 SDPA，同时依据 cuBLASLt 记录修正混合 DiT 最后投影。M=384/768、N=64、K=2048 分三段，M=256/512 分五段，负向预测恢复逐字节一致。[A25](benchmark/mp-matrix-v25.csv) 将 Qwen 的 PV 缩放改为每四个键独立一组，首层 1406976 个输出完全一致，最终文本从第 325 行起仍有偏差。两次完整采样均未达标。

为定位剩余误差，`ANIMA_TRACE_PROJECTIONS=1` 与 `ANIMA_TRACE_ALL_TEXT=1` 在单图验证时导出每一层正向文本注意力。运行 `cargo run -p anima-vulkan --release --example check_text_attention -- artifacts/mp/large/x26-cuda/diag`，输入为原生 CUDA 自由采样产生的 Q、K、V 和对应注意力输出。该测试仅定位后端算子差异。独立 Forge 参考保持不变。

| 固定输入实验 | 40 层位差数 | 结论 |
|---|---:|---|
| A26 | 61 | 28 层 Qwen 有 54 个不同值，12 组适配器注意力有 7 个 |
| A27 | 34 | 仅按最大相对概率分配范围，使 V 的低位丢失 |
| A28 | 261127 | 放大后的概率可超过 1，无符号移位导致非有限值 |
| A29 | 13 | 有符号指数修正溢出，独立分配 V 的指数范围 |
| A30 | 3 | 适配器按八项独立缩放，12 组全部一致，Qwen 仍有误差 |
| A31、A32 | 0 | 限制每键放大幅度，保留行内四项分组和乘加顺序 |

原始输出在 `artifacts/mp/qcmp-26.log` 至 `qcmp-32.log`。A31 另从种子启动 [两端完整自由采样](benchmark/mp-matrix-v31.csv)，四组共 220 个节点通过，212 个逐字节一致，包括 48 个逐步 latent。剩下八项为 VAE 和 RGB。DPM++ 2M 的 CUDA / Vulkan PSNR 为 60.60 / 60.67 dB，Euler A 为 47.54 / 47.62 dB。未改变任何阈值。
## A32 冻结程序的合并复测

[全部 1148 个节点](benchmark/mp-matrix-v32-all.csv) 来自 `artifacts/mp/large/mp-matrix-v32-all`，程序为 `artifacts/mp/v32.exe`。包括双端各 10 组，标准版五组、2.9B、Silvermoon、双 LoRA、长提示两组。共 1108 项逐字节一致，含全部 240 个去噪 latent。20 个 VAE 和 20 个 RGB 节点均在原阈值内。该矩阵覆盖显式 FP16 参考。另在 `artifacts/mp/large/precise-a32-{standard,long}` 完整执行两轮 Precise，合计 224 个 latent 逐字节一致，两份 metrics.csv 各自与 `artifacts/round2/verified` 中的历史结果文件同字节。硬件测试 `artifacts/mp/hw-a32.log` 中 28 项通过。
