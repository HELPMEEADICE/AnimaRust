# Euler A 和 DPM++ 2M 自由采样复验

RTX 4080 SUPER 上使用原始标准版、独立 Qwen3 和 Qwen Image VAE，CFG 4、shift 3、CPU 随机源，未使用 LoRA。每次只将种子和提示词等正常生成参数传给引擎。使用已生成的 Python 参考做输出比较。CUDA 与 Vulkan 精确模式合计 **16 组全部通过**，分别记录 432 个节点。两端的 176 份去噪 latent 与参考文件逐字节一致。每组 VAE 和 RGB 仍有误差。

- [CUDA 逐节点结果](solver-matrix/cuda.csv)使用 0fba718 对应的单后端 PTX 构建。
- [Vulkan 精确模式逐节点结果](solver-matrix/vulkan.csv)使用 a006021 对应的双端构建及 `--vulkan-precise`。快速模式使用不同的内积与归约次序，不在这项逐字节认证范围。新版 CLI 对表中两种采样器在设备支持时自动启用精确计算。
- 优化 KV 尾部与分块复用后，以 5cf264e 对应的双后端构建再次运行 `--devices vulkan --exact-steps`。未指定模式开关，CLI 自动选中精确路径。再次生成的 432 行指标 CSV 与前次逐字节相等，SHA256 为 `6e676042638fc69339aaca635d00a6ede11ad8e8ccb19197e3c3e9da44449937`。
- [原始误差](samplers.md)、[积分器回放](solver-replay.md)、[Vulkan 分组缩放修正前](solver-matrix/vulkan-before.csv)均保留。发布的[验收阈值](../tools/fp16-flow.json)与 CLI 误差判断未变。图像须同时满足 PSNR ≥ 32 dB、SSIM ≥ 0.95。每一步都要求相对 RMSE ≤ 0.02 且余弦相似度 ≥ 0.9998。

| 分辨率 | 种子 | 步数 | 采样器 | CUDA PSNR / SSIM | Vulkan 精确 PSNR / SSIM |
|---|---:|---:|---|---:|---:|
| 384×256 | 1234 | 8 | Euler A | 57.035 / .999673 | 57.093 / .999673 |
| 384×256 | 1234 | 8 | DPM++ 2M | 67.472 / .999974 | 67.339 / .999972 |
| 384×256 | 1235 | 8 | Euler A | 56.768 / .999779 | 56.849 / .999784 |
| 384×256 | 1235 | 8 | DPM++ 2M | 68.533 / .999976 | 68.512 / .999976 |
| 512×512 | 114514 | 8 | Euler A | 57.642 / .999662 | 57.623 / .999662 |
| 512×512 | 114514 | 8 | DPM++ 2M | 62.760 / .999927 | 62.832 / .999928 |
| 512×512 | 1234 | 20 | Euler A | 58.725 / .999707 | 58.655 / .999707 |
| 512×512 | 1234 | 20 | DPM++ 2M | 67.643 / .999953 | 67.638 / .999952 |

独立高分辨率复验采用 CUDA、1024×1024、seed 114514、Euler / Uniform、28 步、CFG 4.5、shift 1。未注入初始噪声。[逐层报告](solver-matrix/cuda1024.csv)通过原阈值，首步模型预测相对 RMSE 为 0.000130，末步 latent 为 0.002394，PSNR 为 44.550 dB，SSIM 为 0.997185。严格的逐位结果只适用于上表配置。

## 定位方法

1. 从参考固定速度场和噪声回放，在网络独立时核对 CPU 正态随机数、两个时间网格、Euler A 流匹配更新顺序和 DPM++ 2M 的多步历史项。DPM++ 2M 的第二步出现了一个 FP32 舍入单位的偏差。当前 CUDA 在设备上批量构造标量系数，Vulkan 使用独立 GLSL 计算。
2. 逐层检查 Qwen 和条件适配器。修正短序列 GQA、矩阵乘法分段方式及 RMSNorm。CUDA [三项补偿乘积](sdpa.md)在独立算子对照中复现了参考的 FP32 高效注意力。Vulkan 用协作矩阵实现相同分组顺序。
3. 对齐 DiT 的时间嵌入、分组 RMS 归约和 RoPE。保持调制与 gate 的乘加分别舍入。结合输入投影的非对齐 K 和单行投影处理，使最初失败的短轨迹都通过。
4. Vulkan 在 512² 的 20 步 DPM++ 2M 测试中首次于第 6 步产生误差，第 19 步相对 RMSE 为 0.05270，即使最终图像 32.42 dB 也未通过。重放第 6 步，正向第 23 块和负向第 27 块各有一个自注意力输出落到不同的半精度舍入区间。在概率矩阵乘法中按行分组平移指数，保留极小概率的贡献，两个块的 4,194,304 个 FP32 输出对齐。再次运行上述全部轨迹后通过。

## 复现

下面的 `$py` 是开发期 Python，`$forge` 指向含 backend 目录的 Forge 根路径。单独运行 `anima-cli generate` 无需这些环境。先生成缺失的参考，已有的参考保持不变。每次使用新输出目录。

```powershell
& $py -B tools/solver_matrix.py --references artifacts/solver-refs --export $forge --exe $cli --out artifacts/solver-run --vulkan-precise --exact-steps
```

`--exact-steps` 在原阈值之外增加逐步一致性检查。使用 `--devices cuda` 或 `--devices vulkan` 可仅测试一端。本次运行使用 `--original artifacts --references artifacts/round2/more`，其中第一组沿用初次失败时的参考。脚本保留错误行、完整 PNG 和报告，任一案例失败返回非零状态。
