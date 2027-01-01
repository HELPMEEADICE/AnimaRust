# 混合精度基准与输入复核

在做跨引擎性能结论前，应先查看 [Forge 精度测量](forge-precision.md)、运行时实际策略和独立逐层结果。完整的 Forge、CUDA 和 Vulkan 管线可通过 [precision_bench.py](../tools/precision_bench.py) 串行测量。计时期间关闭中间转储。每个进程写一张首图，其余图片生成到内存。所有进程退出后，工具按 [原阈值](../tools/fp16-flow.json) 检查首图 RGB，并可用生产采样器代码重放所有随机输入。单独的 RGB 检查无法证明整条轨迹通过。

## Forge FP16 对照首轮

Windows x64，RTX 4080 SUPER，驱动 621.14，Python 3.13.11，Torch 2.10.0+cu130。标准版、独立 Qwen3 和 Qwen Image VAE，无 LoRA。原有湖景提示，512×512，DPM++ 2M / Normal，12 步，CFG 4，shift 1，CPU 随机源，每次一张。使用 `--forge-precision fp16`，原版 FP16 组件加 PyTorch 注意力，关闭 TF32 和 FP16 低精度归约。默认隔离配置在此卡上选择 BF16 和另一套注意力实现，不能与这批数据合并。

三次独立启动都从种子 1234 开始。第三个进程再预热 1235 至 1237，正式样本为 1238 至 1247。Forge 的 16 张图片全部使用自己的初始噪声。离线复算确认每张图的初始噪声、13 个时间点均与 Rust 相同。三次首图的 RGB SHA256 均为 `93f67ac88a0eff1c67de172a444d2eef097fb73fce00b7a8edc66dba1ad09f57`，也与此次独立 Forge FP16 逐层导出的图片一致。

[逐张记录](benchmark/mp-forge.csv)包含全部冷启动、预热和热样本。数据目录为 `artifacts/mp-bench-forge`。

| 指标 | 样本 | 平均 | 中位 | P90 | P95 | 总体标准差 | 最小 | 最大 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 启动到首张 PNG，秒 | 3 | 13.440 | 13.309 | 13.801 | 13.863 | 0.355 | 13.086 | 13.925 |
| 冷运行推理，秒 | 3 | 3.197 | 3.217 | 3.233 | 3.235 | 0.044 | 3.136 | 3.237 |
| 热运行推理，秒 | 10 | 1.152 | 1.001 | 1.771 | 1.813 | 0.335 | 0.910 | 1.856 |
| 热去噪，秒 | 10 | 1.096 | 0.949 | 1.682 | 1.745 | 0.327 | 0.865 | 1.809 |
| 热 VAE，毫秒 | 10 | 36.320 | 31.721 | 51.523 | 62.175 | 13.779 | 25.118 | 72.828 |
| 热去噪，步/秒 | 10 | 11.684 | 12.651 | 13.602 | 13.734 | 2.481 | 6.634 | 13.866 |

首图平均进程启动 0.032 秒、初始化 8.522 秒、加载 1.608 秒、写 PNG 0.040 秒。三个进程的最高工作集为 11,127.4 MiB。第三进程的 Torch 峰值分配为 5,605.6 MiB，同时段观测到整张显卡的最高占用为 6,834 MiB。

种子 1244 和 1245 耗时 1.762 和 1.856 秒。第三进程的 `gpu.csv` 显示在这段时间内利用率曾降至 15%，SM 时钟仍有 2,805 MHz。单凭该采样不能确定主机调度、竞争负载或其他原因。两张都保留在统计中。这组热样本波动较大，不适合判断小幅性能变化，需要在减少其他主机负载后另做重复实验。

## 原生 Auto 首轮，CFG 合批

`artifacts/mp-bench-batched` 使用 `--forge-results` 复用上表的原始 Forge FP16 测量，并在同一台机器运行 CUDA 和 Vulkan。每个后端均用新进程冷启动三次，第三进程再预热三张并测十张。逐张核对了 CFG 批量 2 和每步调用次数，原生内存模式实际为 high。程序为开发版 `artifacts/mp/v4.exe`，SHA256 为 `d6c1f7f7c13d474e3644667fcc04311549ab19e82c3a7419e6df1aa75c40e903`。[完整统计](benchmark/mp-batched.csv)覆盖三种引擎和全部测量阶段。

| 指标，秒 | 样本 | 平均 | 中位 | P90 | P95 | 总体标准差 | 最小 | 最大 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA 启动到首张 PNG | 3 | 6.009 | 5.959 | 6.372 | 6.424 | 0.363 | 5.591 | 6.476 |
| Vulkan 启动到首张 PNG | 3 | 8.884 | 8.492 | 9.746 | 9.903 | 0.847 | 8.100 | 10.059 |
| CUDA 冷运行推理 | 3 | 3.611 | 3.641 | 3.679 | 3.684 | 0.078 | 3.505 | 3.688 |
| Vulkan 冷运行推理 | 3 | 8.286 | 7.997 | 9.007 | 9.134 | 0.707 | 7.601 | 9.260 |
| CUDA 热运行推理 | 10 | 1.198 | 1.198 | 1.213 | 1.215 | 0.012 | 1.179 | 1.217 |
| Vulkan 热运行推理 | 10 | 2.675 | 2.673 | 2.695 | 2.703 | 0.019 | 2.643 | 2.711 |

| 热运行中位数 | 去噪，秒 | 平均每步，毫秒 | 步/秒 | VAE，毫秒 | 首图 PSNR dB | 首图 SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Forge FP16 | 0.949 | 79.07 | 12.651 | 31.72 | 参考 | 参考 |
| CUDA Auto | 1.130 | 94.14 | 10.622 | 61.94 | 33.731 | 0.98231 |
| Vulkan Auto | 2.581 | 215.06 | 4.650 | 89.01 | 33.673 | 0.98276 |

两个原生后端的主要耗时均在去噪。第三进程的峰值工作集分别为 CUDA 5,595.8 MiB 和 Vulkan 5,169.5 MiB，原生跟踪的峰值分配分别为 6,546.6 和 7,777.9 MiB。整卡占用采样峰值分别为 9,126 和 10,465 MiB，温度上限分别为 66.95 和 63.96 °C。Forge 第三进程峰值温度 65.02 °C。这批测试中，原生程序工作集较小，整卡占用采样峰值较高。

三次独立冷启动中各引擎的首图均保持相同 RGB 哈希，原生首图都通过 RGB 阈值。最大像素通道差分别为 182、197，不能从首图指标推断逐层通过。另见[独立逐层验证](mixed-matrix.md)和[固定输入 VAE 实验](vae-benchmark.md)，不同实验分别标识所用程序。

本轮仅作诊断。Forge 样本与原生程序的测量时段不同，且 Forge 热样本有明显波动。Auto 使用 FP32 文本矩阵计算、FP16 DiT、FP32 softmax 和 FP32 VAE 注意力，CUDA 用 MMA，Vulkan 用协作矩阵。它与 Forge 默认 BF16 / SageAttention 的路径不同，与显式 FP16 的中间存储和部分算子也有差异。这里没有给出严格同精度的性能结论。

## 运行

在仓库根目录使用新的输出路径。需要可信的 Forge 安装及其开发环境、`psutil`、`numpy`、Pillow、SciPy 和 `nvidia-smi`。工具按 NVIDIA 设备 0 采样，核对设备名称和驱动，适用于本机单独显卡。一次只运行一套基准，避免其他推理或编译抢占资源。模型、LoRA、噪声与程序在启动前计算 SHA256，文件系统可能已有缓存。

```powershell
$forge = 'G:/sd-webui-forge-neo-aki-v1/sd-webui-forge-classic'
$py = "$forge/../python/python.exe"
cargo build --release --locked -p anima-cli
cargo build --release --locked -p anima-sampler --example benchmark_inputs
$common = @('-I','-B','tools/precision_bench.py','--forge',$forge,
            '--exe','target/release/anima-cli.exe','--precision','auto',
            '--inputs','target/release/examples/benchmark_inputs.exe',
            '--forge-precision','fp16')
& $py @common --out artifacts/new-mp
```

工具默认按轮次轮换引擎的启动顺序。可先启用 `--engines forge`，随后用 `--forge-results` 引用该次完整基准。此时会读回并核对配置、样本数、设备、驱动、输入摘要、计时和 PNG。原目录保持不变。两批测量发生在不同时段，需同时保留两批温度、时钟与负载记录。

```powershell
& $py @common --engines forge --out artifacts/new-mp-forge
& $py @common --forge-results artifacts/new-mp-forge --out artifacts/new-mp-native
& $py -I -B tools/test_precision_bench.py
```

| 参数 | 作用 |
|---|---|
| `--forge-precision default` | 在隔离副本保留 Forge 自身的选择，和显式 `fp16` 分开计量 |
| `--precision`、`--text-precision`、`--dit-precision`、`--vae-precision`、`--attention`、`--memory` | 传给原生 CLI。每种策略各用新目录，检查实际路径 |
| `--serial-cfg` | 请求 Forge 和原生程序串行执行正负条件。默认 CFG 4 期望两路合批，CFG 1 仅用一路。逐张核对原生 `cfg_batch` 与 Forge 实际前向次数和批次。与历史 Forge 数据合并时也要匹配 |
| `--noise FILE` | 重复注入同一份小端 FP32 初始噪声，仅用于固定输入基准。注入时两边都不消耗初始随机数，Euler A 后续增量从各自的首个随机抽样开始 |
| `--rng CPU` 或 `--rng NV` | 默认 CPU。自由采样不传 `--noise`，按种子独立生成。可用 `--inputs` 比较整条随机数流 |
| `--model`、`--text-encoder`、`--vae`、`--lora PATH:WEIGHT` | 指定分离的模型组件和可重复 LoRA。Forge 使用本机内置网络映射，记录切换耗时。量化布局及合并策略需单独核对 |
| `--cold 3 --warmup 3 --hot 10` | 正式测量的默认及最小数量。用 `--hot 20` 扩大样本。单独的 `--smoke` 仅作接线检查 |

扩展测量按分辨率、步数、采样器逐一执行。以下为覆盖清单的运行示例，结果以实际目录和独立验收为准。

```powershell
foreach ($size in '512x512','768x768','1024x1024','832x1216','1216x832') {
    $w, $h = $size.Split('x')
    foreach ($n in 12,20,28) {
        foreach ($s in 'euler','euler-a','dpmpp-2m') {
            $dest = "artifacts/new-matrix/$size-$n-$s"
            & $py @common --width $w --height $h --steps $n --solver $s --out $dest
            if ($LASTEXITCODE) { Write-Warning "Review $dest ($LASTEXITCODE)" }
        }
    }
}
```

## 数据口径

- `config.json` 和各进程的 `launch.json`、`results.json` 记录请求、文件摘要、实际启动命令、组件精度和内核选项。Forge 的隔离临时目录由脚本清理。每个进程使用独立 CUDA 缓存路径，Vulkan 驱动缓存可能保留。原生测量清除 `ANIMA_*` 开发开关。Forge 的 `default` 也不读取个人 WebUI 配置。
- `images.csv` 与 `summary.csv` 区分三类图片。百分位在相邻排序样本之间做线性插值。每张的 it/s 取步数除以此张去噪时间，表格按逐张速率统计。图片批量为 1，CLI 的 `--batch-size` 指同一实例内依次生成的数量。
- `inference_s` 为不含 PNG 的墙钟时间。Forge 从请求对象构造计至执行并同步完成。原生从调用 `Engine::generate` 计至返回。首图另列 PNG 编码及落盘时间。进程启动以子程序记录的进入时间为准，首图总等待按创建进程至 PNG 最后修改的系统时间估算。Forge 初始化涵盖 WebUI 导入和首次 CUDA 初始化，后者未独立分离。原生模型打开阶段不含全部按需上传。
- `steps.csv` 记录单步时间。Forge 各阶段为 CUDA Event 区间，包含主机提交空隙。单步从首次调用 DiT 计至下一步首次调用或退出采样。Rust 各阶段为墙钟时间，单步按完成回调分段，首步扣除文本时间。两端的阶段边界有差别。GPU 算子时间另行测量。
- `gpu.csv` 约每 250 毫秒加查询时间记录一次设备状态。显存属整张卡且可能漏掉短峰值。`host.csv` 约每 100 毫秒记录一次进程和系统内存。引擎跟踪分配与驱动占用分开看。单图和连续运行进程的峰值分开统计。
- `report.json` 记录合并结果、逐进程证据、精度差异和首图误差。使用 `--inputs` 时，[独立验证程序](../crates/anima-sampler/examples/benchmark_inputs.rs) 直接调用生产采样器的 `sigmas`、`CpuRng` 或 `NvRng`，根据真实参数复算每一份抽样，与 [Forge 工作进程](../tools/precision_bench_forge.py) 记录的 FP32 字节摘要逐一核对。该程序只在计时外使用。随机数、网格或首图超限时保留结果并返回非零。工具始终保留 `strict_comparison=false`，因为算子及逐层验收还需独立证明。
## 独立检查连续生成的图片

常规基准只写每个进程的首图。不能据此推断全部热图都通过。将原命令加上 `--save-images` 并使用另一个全新目录，写出每张 PNG 和 RGB 摘要。该模式不生成速度统计。再执行 `tools/check_bench_images.py <采集目录> --out <新核验目录>` 检查每张图。A12 的历史审计可核对 6 对首图，另 26 对缺少原图。不能用后续重跑的数据替补。Forge 每步投影交叉注意力 K、V，原生 High 每次生成内按步复用。CUDA 的文本计时包含流同步。两端文本耗时不能视为实际重算次数。
### A19 连续出图复核

`artifacts/mp-capture-v19` 独立采集三方各 16 张图，`artifacts/mp/bench-images-v19` 保留重读和比较记录。[32 对逐图 RGB](benchmark/mp-images-v19.csv) 全部通过。种子 1234 的冷启动各三张，1235 至 1247 预热与连续生成各一张。CUDA 最低 PSNR 61.72 dB、最低 SSIM 0.99978，Vulkan 最低 61.86 dB、0.99978。此处逐张核验保存的像素，没有对每个种子转储网络中间层。性能数据仅采用 `artifacts/mp-bench-v19`。

### A20 独立采集与 A19 对照

A20 在 `artifacts/mp-capture-v20` 重新运行 Forge 显式 FP16、CUDA Auto、Vulkan Auto，未复用历史 Forge 记录。每端三张种子 1234 的首图、三张种子 1235 至 1237 的预热图和十张种子 1238 至 1247 的连续生成图。每张都保存 PNG。原生端和[本次计时](performance-optimization.md)使用相同的 `artifacts/mp/v20.exe`，SHA256 为 `49ff7024458d446524e4cb17e0a253438a7074d0460b1804e21f33203d4297ad`。两批记录的显卡、驱动、模型摘要、正负提示、采样参数、随机流重放和时间网格相符。计时批次只保留九张首图，其 RGB 摘要分别与独立采集相同。

[核验工具](../tools/check_bench_images.py)按引擎、进程编号、图像序号和种子匹配。复读 48 份 PNG，文件和解码后 RGB 的 SHA256 均与采集时记录相符。两个原生后端各有 16 对与同轮 Forge 的比较，全部通过 RGB 阈值。下表按各项分别取最差值。

| 原生引擎 | 通过 | 最大通道差 | 最低 PSNR dB | 最低 SSIM |
|---|---:|---:|---:|---:|
| CUDA Auto | 16/16 | 8 | 61.716 | 0.999781 |
| Vulkan Auto | 16/16 | 8 | 61.862 | 0.999779 |

再按相同引擎和样本逐个对照 A19，两次采集的 48 个对应 PNG 均逐字节相同。`artifacts/mp/bench-images-v20/metrics.csv` 与 A19 原始 CSV、Windows 工作区的[逐张指标](benchmark/mp-images-v19.csv)均为 5,091 字节，SHA256 为 `782d366503657fb894d191ab641ed927478059a5955de453b67a1b94d5d36fde`。Git 源码归档将 CRLF 归一为 LF，内容仅换行不同。A20 保留独立的 `report.json` 和原始图像。上述一致性指同一引擎的版本间比较，跨引擎误差见表。

本次全图采集不用于速度统计。全图 RGB 比较也不包含逐种子的中间层验收。不同尺寸和提示词需分别验证，见 [A20 解压程序检查](release-a20.md)。复验时沿用上面的 `$common`，分别指定新的采集和核验目录。

```powershell
& $py @common --save-images --out artifacts/new-mp-capture
& $py -I -B tools/check_bench_images.py artifacts/new-mp-capture --out artifacts/new-mp-images
```
## A33 的 Euler 与 Euler A

沿用本页 512²、标准版、无 LoRA、12 步、CPU 随机源、CFG 4、shift 1、每次一张的显式 FP16 设置。每个引擎和采样器单独进行三次冷启动、三次预热、十次热推理。下表为热推理墙钟中位数和 P95，单位秒。计时不含写盘。VAE 注意力、常驻张量及缓存策略仍有差异，所有记录的 strict_comparison 均为 False。不能推断与缺省 BF16 引擎的速度关系。

| 采样器 | Forge | CUDA | Vulkan |
|---|---:|---:|---:|
| Euler / Uniform | 0.882931 / 0.890049 | 1.071057 / 1.094765 | 1.548787 / 1.557131 |
| Euler A / Simple | 0.886360 / 0.903434 | 1.055720 / 1.073633 | 1.539287 / 1.555891 |

[完整统计](benchmark/mp-sweep-a33.csv)对应本地 artifacts/mp-sweep-a33。跨引擎冷热数据和各子阶段时间分开记录。
