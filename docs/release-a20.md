# Windows 混合精度开发快照 A20

快照对应提交 `a5ea15226fe2df7c2e1a80ad94658f29bcf70eb8`，版本为 `0.1.0-dev`。三种 Windows x64 包解压后的 Precise 检查全部通过。双端包的 Auto 长提示词测试有四组失败，仍未达到 v0.1.0 发布要求。

## 归档和校验

本地目录为 `artifacts/mp/packages-a20`。源码由 `git archive` 导出，ZIP 注释与上述完整提交号一致。三个运行包由 [package.ps1](../tools/package.ps1) 构建。CUDA 版和双端版内嵌 PTX，CUDA 推理需要驱动及 CUDA 12 的 cuBLAS、cuBLASLt。Vulkan 运行不需要 CUDA Toolkit。模型、LoRA、Python 和这些 DLL 均不随运行包分发。

重新读取四个文件并检查 ZIP 条目、CRC 和 SHA256。结果与同目录的 `SHA256SUMS.txt` 和 `artifacts/mp/audit-pack-a20.json` 一致。

```text
019A8186EEACF3C86E04D897757EB46F6A6B10AB4F60FBCDFE822EABE468A86C  AnimaRust-0.1.0-dev-source-a5ea152.zip
17F7A627630DCDE56AADEB1CE37ACD1D267B0DE542A3F50B3DA859ACE3C31A65  AnimaRust-0.1.0-dev-win-x64-cuda.zip
EE82EE6FC386066BF77BD8D3637DDEC734328F4A78B597F229F8FB4657F02892  AnimaRust-0.1.0-dev-win-x64-dual.zip
BFF69095ACB8C5B79BFDB5A2D4876E8ED72F0DBDCDA7C3DC01636AC56677AB1D  AnimaRust-0.1.0-dev-win-x64-vulkan.zip
```

源码包有 294 个文件。每个运行包有 412 个文件，含一个 CLI、许可、依赖清单和技术文档。包内 CLI 摘要与包内校验文件及 `artifacts/mp/smoke-a20` 中解压出的程序三者相符。

| 构建 | ZIP 字节数 | anima-cli.exe SHA256 |
|---|---:|---|
| CUDA | 8,373,943 | `4B3F191AFE48917A40295F9244CC3493C9D6E817618C5C850EA5C048030389BE` |
| 双端 | 8,766,337 | `DC82CCB34DEF7DA5527570D7B5B89B453FBC63FEB17CB88B783F9265CD21E9BA` |
| Vulkan | 7,998,516 | `701CFB3891F018E898EC5D266CE0D130B4B27B1EBE44D3E6EA637313780F5BF8` |

## 解压后的 Precise 验证

[check-package.ps1](../tools/check-package.ps1) 在受限 PATH 下运行。设备 0 为 RTX 4080 SUPER，Vulkan 还枚举到 Intel UHD Graphics 770。Intel 未参与推理。CUDA 两次运行的模块记录均有 `cublas64_12.dll` 和 `cublasLt64_12.dll`。Vulkan 两次均有 `vulkan-1.dll`，未观察到 cuBLAS。四份模块采样均未发现 NVRTC、Python、Torch 或 ONNX Runtime。

对照为 `artifacts/solver-dpmpp-2m/ref`，标准版、384×256、DPM++ 2M / Normal、8 步、CFG 4、shift 3，无 LoRA。只提供 CPU 种子 1234，自由采样。每次的 51 个节点均通过[既有阈值](../tools/fp16-flow.json)。逐文件比较确认 49 个节点与参考逐字节相同，含所有八步 latent。其余两项为 VAE 和 RGB。同一后端在独立包与双端包的 PNG 文件逐字节相同。CUDA 与 Vulkan 的像素有差异。

| 实际后端 | 运行目录 | VAE 相对 RMSE | RGB 最大绝对差 | PSNR dB | SSIM |
|---|---|---:|---:|---:|---:|
| CUDA | `cuda-cuda`、`dual-cuda` | 0.000289 | 2 | 67.472 | 0.999974 |
| Vulkan | `vulkan-vulkan`、`dual-vulkan` | 0.000306 | 2 | 67.339 | 0.999972 |

各运行目录下有 `report.jsonl`、`modules.txt`、`trace`、`progress.log` 和 `result.png`。汇总日志为 `artifacts/mp/check-pkg-a20.log`。复验需使用新目录。

```powershell
./tools/check-package.ps1 -Packages artifacts/mp/packages-a20 -Reference artifacts/solver-dpmpp-2m/ref -Out artifacts/new-smoke-a20 -ExactSteps
```

## Auto 覆盖范围

解压出的双端 CLI 另做了长提示词自由采样。见 `artifacts/mp-matrix-v20-long`，其中 `config.json` 的程序摘要与上表双端版相符。Forge 显式 FP16，512×384，12 步，串行 CFG 4，shift 3，CPU 种子 9876。每组完整比较 55 个节点。DPM++ 2M / Normal 在两端的第 11、12 步和 RGB 超限，CUDA 另有 VAE 超限。Euler A / Simple 两端均在 VAE 和 RGB 超限。后续代码变更不计入本快照。

另有[三方计时](performance-optimization.md)及[独立 48 张出图复核](precision-benchmark.md)。这两项使用 `artifacts/mp/v20.exe` 和 512² 短提示，程序与解压版的 SHA256 不同。该组像素结果不能代替上面的长提示词回归。Linux x86-64 和 AArch64 仅有检查日志，未验证运行。SM75、本机 Forge 缺省 BF16 / SageAttention 以及完整性能矩阵仍待验收。
