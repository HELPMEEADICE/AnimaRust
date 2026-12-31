# 固定真实模型预测的积分器差分

在 384×256、8 步、shift 3 的两组短轨迹中，固定每次模型预测后，Rust 的 Euler A 与 Forge CUDA 逐位一致。DPM++ 2M 的末步相对 RMSE 为 **2.441×10⁻⁷**。这两组 Rust 积分输出和 Forge 采样代码在 PyTorch CPU 上的输出均逐位一致。

[原始自由运行](samplers.md)中，两组末步相对 RMSE 分别为 0.010135 和 0.174160。这里把每一步的 CFG 速度固定，切断了 latent 微小偏差经下一次网络预测继续放大的路径。测到的积分器自身误差远小于该历史差距。这个结果不能替代完整模型复测，也不能区分网络中的所有误差来源。原有阈值、通过状态和原始记录均保留。

## 实验设计

Windows x86_64，Rust 1.97.0 GNU release，RTX 4080 SUPER，PyTorch 2.10.0+cu130。使用标准版 Anima、Qwen3 0.6B、[数值参考](numerical-validation.md)中的湖景提示、CFG 4、seed 1234、CPU 随机源。每个 latent 为 `[1,16,1,32,48]`，共 24,576 个 FP32 元素。

1. [导出脚本](../tools/solver_export.py)使用既有参考工具装载真实网络与权重，计算正负条件、每一步正负预测及 `negative + 4 × (positive − negative)`。Forge 的调度函数和原始 k-diffusion 代码分别运行 Euler A / Simple、DPM++ 2M / Normal。保存初始噪声、每次 CFG 后的速度、实际 sigma、祖先噪声和每步结果。两组实时推理得到的八个 latent 都与历史 Python 参考逐字节一致。
2. Python 从磁盘读取速度和噪声，分别用同一段 Forge 采样代码在 CUDA 与 CPU 上重新积分。CUDA 回放须逐位重现实时推理。两组均通过。CPU 只重放积分运算，不执行网络。
3. [Rust 示例](../crates/anima-sampler/examples/solver_replay.rs)调用公开的 `anima_sampler::sample`，由生产代码自行生成时间网格、更新 latent、保留 DPM 历史量。回调仅读取模型速度和祖先噪声，只有初始 latent 从文件加载。中间各步都沿用本次积分的输出。额外用 Rust 的 `CpuRng` 重新生成初始噪声和七次祖先噪声，本机构建全部逐位相同。
4. [分析脚本](../tools/solver_report.py)核验导出文件的 SHA256，比较每步结果，并用各端单独记录的标量系数与同一输入重建整条轨迹。要求重建结果与对应实际输出逐位相同，以排除诊断公式和实际计算顺序不一致。截短速度文件时，Rust 长度检查和 Python 摘要检查都报错。

## 每步结果

Euler A / Simple 的八步与 CUDA 参考最大绝对误差和相对 RMSE 均为零。以下为 DPM++ 2M / Normal 对 CUDA 参考的结果。相对 RMSE 使用参考 latent 的均方根归一化。旧值来自提交 `d033043`，修复后来自 `2e8bc4b`。

| 步 | 输入 sigma | 修复前相对 RMSE | 修复后相对 RMSE | 修复后最大绝对误差 | 修复后不同元素数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.000000 | 0 | 0 | 0 | 0 |
| 2 | 0.947542 | 2.153e−8 | 2.153e−8 | 2.384e−7 | 4888 |
| 3 | 0.882788 | 8.423e−8 | 8.423e−8 | 4.768e−7 | 18344 |
| 4 | 0.800837 | 8.360e−8 | 8.360e−8 | 7.153e−7 | 15622 |
| 5 | 0.693793 | 1.185e−7 | 1.185e−7 | 8.345e−7 | 16799 |
| 6 | 0.548046 | 1.747e−7 | 1.598e−7 | 8.345e−7 | 15392 |
| 7 | 0.337972 | 3.070e−7 | 2.452e−7 | 1.907e−6 | 11698 |
| 8 | 0.008929 | 3.054e−7 | 2.441e−7 | 1.907e−6 | 11682 |

## DPM++ 2M 的舍入来源

Forge 取 `t = -log(sigma)`、`h = t_next - t`，再按 `a = exp(-t_next) / exp(-t)`、`b = -expm1(-h)` 更新状态。二阶校正系数按 `r = h_previous / h`、`k = 1 / (2 × r)` 计算。即使数学等价，把 `a` 化简成 sigma 的比值也会跳过两次指数运算的舍入。当前实现保留该顺序。

第 6 步的 `h` 为 0.4833948612213135。高精度十进制计算的 `1 − exp(−h)` 约为 0.3833137302018789468，舍入到 FP32 得到 `0x3ec441b2`。本机原有的单精度 `exp_m1` 给出 `0x3ec441b3`，相差一个可表示数。修复只对每个非末步的该标量用 FP64 求值后转回 FP32，模型、时间网格和 latent 更新精度均未改变。新增四个系数舍入回归用例。

修复后，CUDA 与 Rust 在第 2–5 步仍有标量差异。第 2 步的 `t_next`、`h`、`b`、`k` 各差 1 ULP。第 3 步的 `k` 差 2 ULP，其他不同的系数最多差 1 ULP。第 4、5 步部分系数差 1 ULP。第 6、7 步的系数相同，之前积累的误差仍会影响输出。不同设备、数学库和调度参数需重新测试。

## 复现

只在开发环境使用已有 Forge Python。导出目录应为新目录。Rust 示例自身只需采样器库和导出数据。

```powershell
$root = 'G:\sd-webui-forge-neo-aki-v1'
$forge = Join-Path $root 'sd-webui-forge-classic'
$py = Join-Path $root 'python\python.exe'
$run = 'artifacts/solver-replay'
& $py -B tools/solver_export.py --forge $forge --output $run
cargo run --locked --release -p anima-sampler --example solver_replay -- $run
& $py -B tools/solver_report.py $run --csv "$run/steps.csv"
```

本次采集按步序拼接八个小端 FP32 速度文件后，Euler A 的 SHA256 为 `1a7779e6efe1860faf3ced2ca5b1be33d6562865ce0f9a6f20fc056350fcec1e`，DPM++ 2M 为 `095e5ca14d4cf8c6257698f9385afa7256b359ca48af57420c433ea2cf9c8612`。每次采集对应的 `manifest.json` 另含每个原始文件和 Forge 代码的摘要。仓库未包含模型或中间张量。
