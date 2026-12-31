# 独立 GGUF 与浮点 LoRA

Windows x64、RTX 4080 SUPER，原生引擎从 `a14ceef` 的干净源码独立构建。使用 [Anima-base-v1.0-Q4_K_S](weights.md) 与单独指定的 Qwen3 0.6B、Qwen Image VAE。模型 SHA256 为 `dfdc31a53edae35e1485c3f647214bc78ffb4fe3855f35a8946dd562fb0ccc3b`。风格 LoRA `jinchi_style_anima_v1.safetensors` 的 280 个 rank 32 投影全部匹配，分别落在 248 个 Q4_K 和 32 个 Q5_K 矩阵上。Rust 加载器和独立 Python 目录检查的分布一致。

## 整图数值

采用 [reference.py](../tools/reference.py) 的湖景正负提示，512×512、Euler / Uniform、12 步、CFG 4、shift 1、seed 1234、LoRA 强度 0.6。参考用 Python gguf 逐矩阵解码同一份模型，按本机 Forge 网络定义执行，在原始输入上独立计算低秩增量。以下结果衡量同权重执行的一致性，未衡量量化造成的模型质量损失。

每个后端各启动两个新进程。第一次用 `generate` 自行产生噪声，第二次用 `validate` 只注入参考初始噪声。两个过程都独立迭代全部 12 步，没有重置中间潜变量。每次均按[既有阈值](../tools/fp16-flow.json)检查 55 个节点和保存的 PNG，四次共 220 项通过。同一后端的两份初始噪声和全部后续张量逐字节相同，故每端只保留一份完整 CSV。原生与 Python 指标计算器的最大差小于 3.5×10⁻¹³。

| 逐层报告 | 28 块最大相对 RMSE | 第 12 步相对 RMSE | VAE 相对 RMSE | RGB 平均绝对误差 | PSNR dB | SSIM | 跟踪峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CUDA](gguf-lora/cuda.csv) | 0.000630 | 0.002290 | 0.014137 | 0.4062 | 46.400 | 0.996787 | 2766.86 |
| [Vulkan](gguf-lora/vulkan.csv) | 0.000781 | 0.002197 | 0.013473 | 0.4068 | 46.782 | 0.996830 | 4063.89 |

峰值含逐层转储期间的设备分配，统计范围见[性能与资源](benchmark.md)。驱动内存、分配池和上传暂存的计量差异使两个后端的显存数据无法直接比较。

## 热切换与恢复

[实卡测试](../crates/anima-cli/tests/gguf_lora.rs) 在各自同一个引擎内使用相同提示、256×192、3 步、seed 1234。未加载时先生成一张，之后连续两轮执行以下序列。每端共生成 11 张并比较内存中的 RGB。

1. 开启 0.6，验证图片改变且 280 个目标命中。
2. 尝试强制合并到压缩底模，确认 API 拒绝操作，原低秩增量和 RGB 保持不变。
3. 直接切换为 −0.35，确认与未加载和 0.6 的结果均不同。两轮对应强度的 RGB 必须逐字节一致。
4. 切换为 0，再卸载。两次输出分别与初始 RGB 逐字节一致。

每次生成后执行 `trim()`。CUDA 和 Vulkan 跟踪的初始驻留量分别为 2,186,405,004 和 2,186,405,008 字节。正负强度下两端都只增加 91,750,400 字节，即 87.5 MiB，恰好等于所有 FP16 上下投影的字节数。归零及卸载后均回到初始值。此项覆盖两轮切换，不能替代长期稳定性验证。

## 复现

先准备上述 GGUF 和 LoRA，把 `ANIMA_LORA` 设为适配器的本地文件路径。以下 PowerShell 命令在仓库根目录执行，使用全新的输出目录，并且只读取受信任的本机 Forge 源码、模型及刚生成的参考清单。

```powershell
$forge = 'G:\sd-webui-forge-neo-aki-v1\sd-webui-forge-classic'
$py = "$forge/../python/python.exe"
$env:ANIMA_MODELS = "$forge/models"
$env:ANIMA_GGUF = 'artifacts/quant/anima-base-v1.0-Q4_K_S.gguf'
$dst = 'artifacts/gguf-style'
cargo build --release --locked -p anima-cli
& $py -B tools/reference.py --forge $forge --model $env:ANIMA_GGUF `
    --lora "$($env:ANIMA_LORA):0.6" --output "$dst/reference"
& $py -B tools/gguf_lora.py --reference "$dst/reference" `
    --exe target/release/anima-cli.exe --output "$dst/runs"
cargo test --release --locked -p anima-cli --test gguf_lora -- --ignored --test-threads 1 --nocapture
```

每个运行目录包含 `result.png`、原生输出、各阶段浮点张量、JSON 与 CSV。Python 用于建立同权重对照和开发期验证。热切换测试与正式程序均为原生 Rust。
