# Windows 混合精度开发快照 A33

快照对应提交 `867b558db5332dec6abd8de0876bc686bcca617e`，版本为 `0.1.0-dev`。三种 Windows x64 包解压后共完成四组 Precise 验证。每组 51 个参考节点全部通过，8 步 latent 均与参考逐字节一致。v0.1.0 的完整发布验收仍在进行。

## 归档和校验

本地目录为 `artifacts/mp/packages-a33`。源码由 `git archive` 导出，ZIP 注释中的完整提交号与本快照一致。三个运行包由 [package.ps1](../tools/package.ps1) 构建。CUDA 版和双端版内嵌 PTX，CUDA 推理需要驱动及 CUDA 12 的 cuBLAS、cuBLASLt。Vulkan 运行无需 CUDA Toolkit。运行包未附带 DLL、Python、模型、LoRA 或生成图。

复核四个 ZIP 的实际字节数、条目、CRC 和 SHA256，结果与包目录中的 `SHA256SUMS.txt` 及 `artifacts/mp/audit-pack-a33.json` 一致。

```text
681A8241DF447CD1E64C23A18181B1D08A154A37ECB6622FC87666373E5A9CA2  AnimaRust-0.1.0-dev-source-867b558.zip
F8F66735B8693F83B9E0A5ACF67D8097D111EBBE778F61330A63BCE876F1DB2D  AnimaRust-0.1.0-dev-win-x64-cuda.zip
D75A3980408088A3BE98D9FE24F10E6FCC94152C2BB56AFD2DC640A7ED05DE0F  AnimaRust-0.1.0-dev-win-x64-dual.zip
D07597E1FFBA36B3AB805C8B322828795AD1906BD9E9FFC2B4F076744E0EFAD0  AnimaRust-0.1.0-dev-win-x64-vulkan.zip
```

源码包为 3,621,939 字节，含 315 个文件。每个运行包有 423 个文件，含一个 CLI、许可、依赖清单和技术文档。逐文件核实三个运行包与 `artifacts/mp/smoke-a33` 中对应解压目录的内容一致，CLI 摘要也与各包内的校验文件相符。

| 构建 | ZIP 字节数 | anima-cli.exe SHA256 |
|---|---:|---|
| CUDA | 8,450,093 | `4946912DBF03F4BA2295619616DABA7D854E27F60E13BF858F1CEA195666A338` |
| 双端 | 8,858,256 | `26357254109DF325F9F3C240179EEAA362A12DBBEADFA13C27B88783DCAF4CDB` |
| Vulkan | 8,068,159 | `B770A857FEF110F6D7B757938DD41D499CE977DC7ABE4F529766B8DEA7446B17` |

## 解压后的 Precise 验证

[check-package.ps1](../tools/check-package.ps1) 在受限 PATH 下运行。三个包均枚举到设备 0 NVIDIA GeForce RTX 4080 SUPER。CUDA 报告 SM89、32,759 MiB。两个 Vulkan 构建还枚举到设备 1 Intel UHD Graphics 770，仅使用设备 0 推理。CUDA 两份模块记录均有 `nvcuda.dll`、`cublas64_12.dll` 和 `cublasLt64_12.dll`。Vulkan 两份记录均有 `vulkan-1.dll`，未观察到 cuBLAS 或 CUDA 驱动模块。四份模块采样均未发现 NVRTC、Python、Torch 或 ONNX Runtime。

参考目录为 `artifacts/solver-dpmpp-2m/ref`。标准版、384×256、DPM++ 2M / Normal、8 步、串行 CFG 4、shift 3、High 显存模式、无 LoRA。只传 CPU 随机源种子 1234，自由采样。CUDA 使用补偿 TF32 注意力，Vulkan 使用补偿协作矩阵注意力。

每次的 `report.jsonl` 包含 51 行节点指标和 1 行运行摘要。用 [compare.py](../tools/compare.py) 按[既有阈值](../tools/fp16-flow.json) 从原始转储和 PNG 重新计算，四组均通过。每组有 49 个参考节点逐字节一致，包含 28 个 DiT 块及全部 8 步 latent。有差异的两项为 VAE 和 RGB。每张 PNG 解码后与本次 `rgb.bin` 一致。

| 实际后端 | 运行目录 | VAE 相对 RMSE | RGB 最大绝对差 | PSNR dB | SSIM |
|---|---|---:|---:|---:|---:|
| CUDA | `cuda-cuda`、`dual-cuda` | 0.000289 | 2 | 67.472 | 0.999974 |
| Vulkan | `vulkan-vulkan`、`dual-vulkan` | 0.000306 | 2 | 67.339 | 0.999972 |

同一后端的独立包和双端包之间，全部 61 个转储文件及 PNG 均逐字节一致。与 [A20](release-a20.md) 对应的四个运行目录逐一比较也完全一致。61 个转储中包含 10 个额外诊断项，参考验收仍按 51 个节点统计。CUDA 与 Vulkan 的结果有 3,279 个像素至少一个通道不同，最大通道差为 2。

| 实际后端 | result.png SHA256 |
|---|---|
| CUDA | `7033162AB1462C7F21AD16DFF96CA194304EE76B8AABA289CB0BC7739FCBC709` |
| Vulkan | `E017CD8003DACF415E3928BF8725CA9FB3034A46847C07B3E38ECFEEB86A3DF1` |

各运行目录下有 `report.jsonl`、`modules.txt`、`trace`、`progress.log` 和 `result.png`。汇总日志为 `artifacts/mp/check-pkg-a33.log`。复验时使用新目录。

```powershell
./tools/check-package.ps1 -Packages artifacts/mp/packages-a33 -Reference artifacts/solver-dpmpp-2m/ref -Out artifacts/new-smoke-a33 -ExactSteps
```

## Auto 覆盖范围

解压出的双端 CLI 另行执行 Auto 自由采样，结果目录为 `artifacts/mp/large/mp-matrix-v33-zip`。`config.json` 记录的程序 SHA256 与上表双端版相符。对照独立 Forge 显式 FP16 参考，20 组自由采样 1148 个节点全部达标。1108 项逐字节一致，含全部 240 个去噪 latent。其余为 20 项 VAE、20 项 RGB。结果文件 metrics.csv 与 [A32 指标](benchmark/mp-matrix-v32-all.csv) 逐行一致。含标准版、2.9B、社区版、单双 LoRA、串行和合批 CFG 及长提示。此处未使用默认 BF16 或 SageAttention。

## 其他平台

Linux x86-64 和 AArch64 仅完成目标检查，日志为 `artifacts/mp/check-a33-x86_64-unknown-linux-gnu.log` 与 `artifacts/mp/check-a33-aarch64-unknown-linux-gnu.log`。Linux 链接、打包和运行未验证。SM75 未进行实卡验证。
