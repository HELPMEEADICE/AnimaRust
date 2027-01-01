# Euler A 和 DPM++ 2M 自由采样复验

标准长度与长提示合计 **20 组**，覆盖 1,084 个逐层比较节点。CUDA 和 Vulkan 精确计算的 224 份逐步 latent 均与同精度参考逐字节一致。此结论只适用于本页所列配置。另行核对的 Vulkan 快速模式存在未达标案例。

[A50 解压版复验](release-a50.md)再次跑完全部 20 组。标准和长提示的指标 CSV 均与 A32 一致。精确参考与显式 FP16、默认 BF16 分开保存。

## 标准长度

RTX 4080 SUPER 上使用原始标准版、独立 Qwen3 和 Qwen Image VAE，CFG 4、shift 3、CPU 随机源，未使用 LoRA。每次只将种子和提示词等正常生成参数传给引擎。使用已生成的 Python 参考做输出比较。CUDA 与 Vulkan 精确模式合计 **16 组全部通过**，分别记录 432 个节点。两端的 176 份去噪 latent 与参考文件逐字节一致。每组 VAE 和 RGB 仍有误差。

- [CUDA 逐节点结果](solver-matrix/cuda.csv)使用 0fba718 对应的单后端 PTX 构建。
- [Vulkan 精确模式逐节点结果](solver-matrix/vulkan.csv)使用 a006021 对应的双端构建及 `--vulkan-precise`。快速模式使用不同的内积与归约次序，不在这项逐字节认证范围。当时的 CLI 对表中两种采样器在设备支持时自动启用精确计算。当前默认按请求选择 Auto。复验时显式指定 `--precision precise` 或 `--vulkan-precise`。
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

## 超过 512 个词元的加权提示

追加 512×384、种子 9876、12 步，其他设置沿用上面的标准版测试。正向提示含两处权重，Qwen 得到 687 个词元，T5 得到 781 个，实际条件形状为 1×781×1024。未注入噪声。以同一份参考分别核对 [CUDA](solver-matrix/long-cuda.csv)、[Vulkan 精确](solver-matrix/long-vulkan.csv) 与 [Vulkan 快速](solver-matrix/long-fast.csv)。

| 路径 | 采样器 | 末步相对 RMSE | RGB PSNR (dB) | SSIM | 原阈值 |
|---|---|---:|---:|---:|---|
| CUDA | Euler A | 0 | 54.787 | 0.999845 | 通过 |
| CUDA | DPM++ 2M | 0 | 64.895 | 0.999968 | 通过 |
| Vulkan 精确 | Euler A | 0 | 54.884 | 0.999848 | 通过 |
| Vulkan 精确 | DPM++ 2M | 0 | 64.931 | 0.999968 | 通过 |
| Vulkan 快速 | Euler A | 0.003983 | 33.023 | 0.984228 | 通过 |
| Vulkan 快速 | DPM++ 2M | 0.034469 | 29.367 | 0.982453 | **失败** |

[修复前](solver-matrix/long-before.csv)四组默认生成中仅 CUDA Euler A 通过。两端词元均无误，Qwen 输出相对 RMSE 约为 0.00041。CUDA DPM++ 2M 的 PSNR 为 29.004 dB。Vulkan DPM++ 2M 的 PSNR 虽有 32.289 dB，但末步相对 RMSE 为 0.02413，超过原有 0.02 上限。

在支持的设备上，CUDA 和 Vulkan 精确模式对 33 到 1024 个词元的因果注意力分别缩放 Q 和 K，按键序累加加权值。每个线程块只为四个查询预留 16 KiB 共享存储。超过 1024 时仍走在线注意力，尚未验证逐步误差。Vulkan 的 64 维适配器改用补偿分块乘积，处理不满一块的末尾。

[分段探针](../tools/check_text_splits.py)对 8 种文本投影尺寸的 2 到 1024 行输入实测了 8,184 种形状，记录为 [59 个连续区间](solver-matrix/text-splits.csv)。每个区间端点用随机矩阵核对至多 29 行、2048 列，所有抽查值逐位相等。Vulkan 单元测试对每个形状复查分段规则。分段取决于参考库及 GPU，区间测量无法代替每种提示长度的整网验证。

快速模式的两项试验均未纳入交付。[仅对齐文本](solver-matrix/long-experiment-text.csv)后，DPM++ 2M 通过，但 Euler A 降到 29.512 dB。[再对齐 DiT 投影分段](solver-matrix/long-experiment-dit.csv)后，Euler A 通过，DPM++ 2M 降到 26.959 dB。两种采样器在支持的硬件上都默认采用精确模式。

## 定位方法

1. 从参考固定速度场和噪声回放，在网络独立时核对 CPU 正态随机数、两个时间网格、Euler A 流匹配更新顺序和 DPM++ 2M 的多步历史项。DPM++ 2M 的第二步出现了一个 FP32 舍入单位的偏差。当前 CUDA 在设备上批量构造标量系数，Vulkan 使用独立 GLSL 计算。
2. 逐层检查 Qwen 和条件适配器。修正短序列 GQA、矩阵乘法分段方式及 RMSNorm。CUDA [三项补偿乘积](sdpa.md)在独立算子对照中复现了参考的 FP32 高效注意力。Vulkan 用协作矩阵实现相同分组顺序。
3. 对齐 DiT 的时间嵌入、分组 RMS 归约和 RoPE。保持调制与 gate 的乘加分别舍入。结合输入投影的非对齐 K 和单行投影处理，使最初失败的短轨迹都通过。
4. Vulkan 在 512² 的 20 步 DPM++ 2M 测试中首次于第 6 步产生误差，第 19 步相对 RMSE 为 0.05270，即使最终图像 32.42 dB 也未通过。重放第 6 步，正向第 23 块和负向第 27 块各有一个自注意力输出落到不同的半精度舍入区间。在概率矩阵乘法中按行分组平移指数，保留极小概率的贡献，两个块的 4,194,304 个 FP32 输出对齐。再次运行上述全部轨迹后通过。

## 复现

下面的 `$py` 是开发期 Python，`$forge` 指向含 backend 目录的 Forge 根路径。单独运行 `anima-cli generate` 无需这些环境。先生成缺失的参考，已有的参考保持不变。每次使用新输出目录。

```powershell
& $py -B tools/solver_matrix.py --references artifacts/solver-refs --export $forge --exe $cli --out artifacts/solver-run --vulkan-precise --exact-steps
& $py -B tools/solver_matrix.py --references artifacts/solver-refs --export $forge --exe $cli --out artifacts/long-run --long-prompt --exact-steps
& $py -B tools/check_text_splits.py --all > artifacts/text-splits.csv
# 保留失败退出码，快速模式尚未通过 DPM++ 2M 长提示
& $py -B tools/solver_matrix.py --references artifacts/solver-refs --devices vulkan --exe $cli --out artifacts/long-fast --long-prompt --vulkan-fast
```

`--exact-steps` 在原阈值之外增加逐步一致性检查。使用 `--devices cuda` 或 `--devices vulkan` 可仅测试一端。本次运行使用 `--original artifacts --references artifacts/round2/more`，其中第一组沿用初次失败时的参考。脚本保留错误行、完整 PNG 和报告，任一案例失败返回非零状态。
