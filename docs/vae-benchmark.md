# 同一末步 latent 的 VAE 实测

在 RTX 4080 SUPER 上，512×512 标准版的独立 VAE 测试通过原有浮点输出与 RGB 阈值。Forge 显式 FP16、CUDA Auto、Vulkan Auto 的热解码中位数分别为 **22.97、58.28、91.98 毫秒**。三者复用同一份采样末步输入，各自重复解码的输出均保持逐位一致。

## 输入和边界

测试目录为 `artifacts/mp-vae`。[独立 Forge 参考](forge-precision.md)取自 `artifacts/mp-forge/fp16`。DPM++ 2M / Normal，12 步，CFG 4，shift 1，种子 1234，正负条件合批。输入 `step12.bin` 的布局为 1×16×1×64×64，单帧，连续小端 FP32。保存每个引擎实际读入的 latent，再检查 SHA256。

| 项目 | SHA256 |
|---|---|
| 末步 latent | `036ef78f21445369ad0720ca33f62eaac5d05e6719d60c589d767b51c6f48f17` |
| qwen_image_vae.safetensors | `a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f` |
| 本次 vae_bench.exe | `bc0b80b634ca457933ef165cefd6af51178e36515d4b5ce1685ec5953a33f709` |

另用五份 512² FP16 参考核对输入变换。对各自的末步 latent 逐通道按 [Rust 解码器](../crates/anima-model/src/vae.rs) 的常数计算 `z * STD + MEAN`，舍入至 FP16 并转回 FP32。相对每份 Forge 的 `diag/vae.input.bin`，65,536 个元素均无差异。对应目录为 `fp16`、`fp16-euler`、`fp16-euler-a-v2`、`fp16-lora-v2` 和 `fp16-serial`。这只检查第一层卷积输入。下表仅使用第一份样本完整解码。

## 时间

使用独立进程，按 Forge、CUDA、Vulkan 的顺序执行。每个进程首次解码后预热 3 次，再测 10 次。表中为墙钟毫秒，包含从主机输入到主机图像张量返回。加载引擎、比较输出和写盘均在计时外。首个样本还包含首次权重上传等一次性开销。标准差按总体计算，百分位做线性插值。[逐次原始值](benchmark/mp-vae.csv)包括所有 42 次解码。

| 引擎 | 首次 | 热均值 | 中位数 | P90 | P95 | 标准差 | 最小 | 最大 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Forge FP16 | 635.50 | 23.43 | 22.97 | 26.35 | 26.83 | 1.79 | 21.57 | 27.32 |
| CUDA Auto | 193.16 | 58.90 | 58.28 | 60.94 | 61.03 | 1.18 | 57.55 | 61.12 |
| Vulkan Auto | 360.33 | 93.16 | 91.98 | 96.23 | 100.04 | 4.00 | 89.54 | 103.86 |

Forge 通过原有 `processing.decode_latent_batch` 解码，观察钩子在裁剪前保留原始输出。Rust 的 [VAE 示例](../crates/anima-cli/examples/vae_bench.rs) 调用与生成共享的解码器，内存模式为 high。Forge 返回张量前包含像素裁剪和范围变换。Rust 的计时止于 `Engine::decode_latent` 返回，`Engine::quantize_rgb` 另行调用。原生卷积采用 FP16 乘数、FP32 累加，部分中间存储和 VAE 注意力仍为 FP32。计时存在这些实现及精度差异，不用于声称严格同精度提速。

Forge 记录的分配峰值为 434.36 MiB，原生跟踪的峰值为 CUDA 738.53 MiB、Vulkan 1496.15 MiB。这三项分别依据各自分配器，包含的暂存区和池化块不同。没有测量本次独立解码的驱动显存、温度或功耗时间序列。进程级采样和多次冷启动见[整图基准](precision-benchmark.md)。

## 数值

按 [既有阈值](../tools/fp16-flow.json) 对比真实 Forge 完整生成中的原始 VAE 输出和 RGB。每个引擎都将首份结果写为浮点张量和 PNG，复读 PNG 并核对与 RGB 转储一致。重复解码另外检查原始浮点结果的位模式。

| 引擎 | VAE 最大绝对差 | VAE 相对 RMSE | VAE 余弦 | RGB 最大差 | RGB MAE | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Forge FP16 | 0 | 0 | 1 | 0 | 0 | ∞ | 1 |
| CUDA Auto | 0.038185 | 0.00120234 | 0.99999928 | 5 | 0.05182 | 60.889 | 0.999744 |
| Vulkan Auto | 0.040283 | 0.00120248 | 0.99999928 | 5 | 0.05151 | 60.906 | 0.999744 |

以候选减去参考，RGB 三通道的平均偏差分别为 CUDA (+0.00063, +0.01073, −0.00572) 和 Vulkan (+0.00167, +0.01138, −0.00486)，单位为 8 位像素值。这一项不涉及上游预测或累计误差。完整出图需另做全量逐层对照。

## 复现

使用新输出路径。`--forge` 可选，只接受从同一安装独立导出的真实 Forge 参考。省略后仅运行原生 CUDA 与 Vulkan。用 `--devices cuda` 或 `--devices vulkan` 可测单端。旧的高精度参考可配 `--precision precise`。另起一次 `--profile` 实验会收集设备算子分布，测量开销应与普通基准分开。

```powershell
$forge = 'G:/sd-webui-forge-neo-aki-v1/sd-webui-forge-classic'
$py = "$forge/../python/python.exe"
cargo build --release --locked -p anima-cli --example vae_bench
& $py -I -B tools/test_mixed_vae.py
& $py -I -B tools/check_mixed_vae.py artifacts/mp-forge/fp16 --forge $forge --out artifacts/new-vae
```

[对照工具](../tools/check_mixed_vae.py)输出 `config.json`、`report.json`、`summary.csv`、`samples.csv` 及每个引擎的日志、首图、比较和完整样本。若任一后端失败，继续执行其余后端并在最后返回非零。目录为本地开发产物，不包含在运行库中。
## A15 卷积与残差融合

`tools/probe_vae_bias.py` 对真实的 `conv2` 和 `decoder.conv1` 注册钩子。输入与输出分别通过前文的 latent、模型和原始解码结果 SHA256 检查。在 `artifacts/mp/vae-bias-run1/results.json` 中，无偏置的 cuDNN 输出转 FP16 再加 FP16 偏置，两层分别有 65,536 和 1,572,864 个元素，均与 Forge 全等。固定 GEMM 的 FP32 累加结果，先加偏置再舍入分别差 14,646 和 369,786 个，先舍入再加偏置分别差 0 和 479 个。3×3 的剩余差异与卷积归约顺序有关。

CUDA 和 Vulkan 在同一次调度中执行两次舍入，复用此算子处理残差，省去中间张量。Precise 保持原逻辑。A15 使用相同 latent 单独重复[两端各 14 次](benchmark/mp-vae-v15.csv)，原始目录为 `artifacts/mp-vae-v15`。CUDA 和 Vulkan 的热中位数为 54.40 和 75.11 ms，原测量为 58.28 和 91.98 ms。10 个热样本 P95 为 55.27 和 91.55 ms。VAE 相对 RMSE 为 0.001055 和 0.001036，RGB PSNR 为 62.27 和 62.35 dB。两端均通过原阈值，仍有性能差距。
