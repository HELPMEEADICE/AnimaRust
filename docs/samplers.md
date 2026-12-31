# 采样和 VAE 的独立验证

后续修正已使 384×256、seed 1234 的 Euler A 和 DPM++ 2M 在两端通过。详见[第二轮自由采样](solver-matrix.md)和[固定速度回放](solver-replay.md)。以下保留修正前的全部误差记录。

## 首轮结果

在 RTX 4080 SUPER 上，标准模型的 DPM++ SDE / Karras 通过了现有阈值。Euler A / Simple 和 DPM++ 2M / Normal 没有通过。对每一组都用同一个 Rust 末步 latent 分别驱动 PyTorch 和 Rust 解码器，取得 57.09 dB 以上的 PSNR。完整图像的主要差异在 VAE 输入阶段已经存在。

## 完整模型

均使用 `anima-base-v1.0.safetensors`、`qwen_3_06b_base.safetensors`、`qwen_image_vae.safetensors`、默认湖景正负提示词、384×256、8 步、shift 3、CFG 4、CPU 随机源、seed 1234，无 LoRA。两端各自生成初始噪声，测得最大绝对偏差 2.38e-7。SDE 构造两段独立布朗增量并按区间长度合并，参考也使用相同随机增量构造方式。这组结果验证 Forge 的积分公式，不能据此声称重现 torchsde 的同种子随机树。

每次包含 51 个对照节点。沿用 [512×512 Euler 的回归阈值](../tools/fp16-flow.json)，无需改动既有阈值即可看到哪些阶段超限。这三个短轨迹用例尚未独立标定。链接可查看首步各层、每次去噪后、原始 VAE 输出与 PNG 的误差。

| 采样器与调度器 | 末步 latent 相对 RMSE | VAE 相对 RMSE | PSNR (dB) | SSIM | 首个超限阶段 |
|---|---:|---:|---:|---:|---|
| [Euler A / Simple](validation/euler-a-cuda.csv) | 0.010135 | 0.092476 | 31.477 | 0.945696 | VAE 输出 |
| [DPM++ 2M / Normal](validation/dpmpp-2m-cuda.csv) | 0.174160 | 0.274591 | 20.837 | 0.863991 | 第 6 步 |
| [DPM++ SDE / Karras](validation/dpmpp-sde-cuda.csv) | 0.003018 | 0.016449 | 43.897 | 0.995279 | 全部通过 |

本轮测量构建 `check2.exe` 的 SHA256 为 `668ea81e53ec9fbf28675ca450e924a165903ee69dcd61c6987f6d06a071741a`。它与[更早的 Euler A 构建](numerical-validation.md)导出的末步 latent 字节相同。

## 分离误差来源

1. **固定解码器**。将两端各自生成的末步 latent 一同交给 Python 参考的 Wan VAE，测量编码、去噪与随机数路径造成的差异如何反映到 RGB。
2. **固定 latent**。用 Rust 的末步 latent 分别运行两端的 VAE，测量解码误差。重放脚本先检查 latent 字节长度，分析脚本再核对 SHA256、尺寸、SDPA 模式及 VAE 路径。
3. 两项都有非线性变换、裁剪和舍入，不能把两个 RMSE 相加来还原端到端误差。

| 采样器 | 固定解码器 PSNR (dB) | 固定解码器 SSIM | 固定 latent PSNR (dB) | 固定 latent SSIM | 固定 latent 的 VAE 相对 RMSE |
|---|---:|---:|---:|---:|---:|
| Euler A | 31.484 | 0.945720 | 57.094 | 0.999678 | 0.003164 |
| DPM++ 2M | 20.837 | 0.863992 | 67.407 | 0.999974 | 0.000291 |
| DPM++ SDE | 43.926 | 0.995299 | 63.269 | 0.999906 | 0.000806 |

[完整隔离数据](validation/decoder-isolation.csv)还包含早期的 Euler A 构建 `build2`。早期构建的固定 latent 结果为 56.862 dB，SSIM 0.999670。

另做一组纯 PyTorch 对照，输入、权重和采样器相同，只将 SDPA 后端改成 MATH。结果如下。

- [Euler A](validation/euler-a-sdpa.csv) 的末步 latent 相对 RMSE 为 0.011428，RGB 得到 30.267 dB 和 0.937566。
- [DPM++ 2M](validation/dpmpp-2m-sdpa.csv) 的 latent 相对 RMSE 从第 5 步的 0.001168 放大到第 6 步的 0.022684，再到第 7 步的 0.104965。末步 0.103858，RGB 得到 25.527 dB 和 0.947814。Rust 与默认参考的对应第 5 到第 7 步为 0.001271、0.045836、0.175658。

上述对照说明这两条短轨迹对注意力实现带来的小扰动敏感。DPM++ 2M 在两种对照中均从第 6 步开始明显放大误差，跨实现差异更大。

## 逐步重放

保留上面的 Rust 完整轨迹，再用 Forge 和 Python 参考模型逐步计算同一输入的输出。每次调用 DiT 前，先保存参考积分器上一次独立计算的输出，再把当前输入替换为 Rust 的初始噪声或上一步 latent。参考侧重新计算正负预测、CFG 和积分。DPM++ 2M 的上一次去噪估计由参考网络在相同的前一步输入上独立计算。Euler A 在覆盖首个 latent 前照常消耗一次初始噪声，使后续增量的随机流位置保持一致。

下表对比两侧输出的相对 RMSE。自由运行使用原始 Python 轨迹作为参考，单步重放使用 Python 在共享输入上得到的结果作为参考。各行链接包含每次输入的 SHA256、采样时间和八步完整数据。

| 采样器 | 步数 | 自由运行 | 单步重放 |
|---|---:|---:|---:|
| [Euler A / Simple](validation/euler-a-local.csv) | 6 | 0.000848 | 0.000259 |
| Euler A / Simple | 7 | 0.002807 | 0.000466 |
| Euler A / Simple | 8 | 0.010135 | 0.001331 |
| [DPM++ 2M / Normal](validation/dpmpp-2m-local.csv) | 6 | 0.045836 | 0.001027 |
| DPM++ 2M / Normal | 7 | 0.175658 | 0.003918 |
| DPM++ 2M / Normal | 8 | 0.174160 | 0.000044 |

DPM++ 2M 第 7 步的 sigma 从 0.337972 降到 0.008929。若 `h = ln(sigma / sigma_next)`，此处二阶修正项的系数 `h / (2 * h_previous)` 为 3.7585。两侧当前和历史去噪估计的差异都可能被放大。共享输入后，第 8 步的误差显著下降，说明该步自由运行时的主要差异已在之前的轨迹中形成。单步结果仍包含网络、积分与随机数值偏差，无法仅凭这些数据将误差归结为某个算子。端到端的两个未通过结果保持不变。

## 复现

以下 PowerShell 命令使用 [数值验证文档](numerical-validation.md) 的 `$py`、`$forge` 变量。切换组合时修改 `$solver` 和 `$sched`，另两组分别传 `dpmpp-2m` 配 `normal`、`dpmpp-sde` 配 `karras`。`compare.py` 超限时会返回非零状态，仍可继续执行解码隔离。

```powershell
$solver = 'euler-a'
$sched = 'simple'
$run = "artifacts/recheck-$solver"
$common = @('--sampler',$solver,'--scheduler',$sched,'--steps','8','--width','384','--height','256','--cfg','4','--shift','3','--seed','1234')
& $py -B tools/reference.py --forge $forge --output "$run/ref" @common
$m = (Get-Content "$run/ref/manifest.json" -Raw | ConvertFrom-Json).args
$weights = @('--model',$m.model,'--text-encoder',$m.text_encoder,'--vae',$m.vae)
& ./target/release/anima-cli.exe generate @weights @common --prompt $m.prompt --negative $m.negative --backend cuda --dump "$run/native" --output "$run/native.png"
& $py -B tools/compare.py "$run/ref" "$run/native" --png "$run/native.png" --limits tools/fp16-flow.json --report "$run/metrics.json"
& $py -B tools/reference.py --forge $forge --vae $m.vae --latent "$run/native/step8.bin" --width 384 --height 256 --output "$run/replay"
& $py -B tools/isolate_vae.py "$run/ref" "$run/native" "$run/replay" --png "$run/native.png" --report "$run/isolation.json"
& $py -B tools/reference.py --forge $forge --output "$run/math" --math-sdpa @common
& $py -B tools/compare.py "$run/ref" "$run/math" --stages noise cond block0 pred step5 step6 step7 step8 vae rgb
if ($solver -in 'euler-a', 'dpmpp-2m') {
    & $py -B tools/reference.py --forge $forge --output "$run/local" --step-inputs "$run/native" @common
    & $py -B tools/isolate_steps.py "$run/ref" "$run/native" "$run/local" --csv "$run/local.csv"
}
```

逐步重放目录只用于诊断，不应作为独立参考目录传给原生验证器。DPM++ SDE 每个非末步还有一次中点求值，当前转储没有对应输入，故不做此项重放。
