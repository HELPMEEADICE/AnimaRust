# 混合推理的设备计时

硬件为同一台 Windows 主机的 RTX 4080 SUPER，SM89，驱动 621.14。采用标准版、512×512、DPM++ 2M / Normal、12 步、CFG 4、shift 1、CPU 随机源。依次运行各引擎。驱动可见 32 GiB 显存，不能据此推断公版卡的容量或性能。

## 采集

为每个进程指定不同的 `ANIMA_PROFILE` 文件。CUDA 在同一有序流上用事件对计时，Vulkan 使用查询池内的时间戳。下例中的 `@flags` 是从对应参考 manifest 取出的模型与生成参数。各引擎跑两张，分析第二张。原始记录见 `artifacts/mp/a{4,5,6}profile-{cuda,vulkan}.json`。

```powershell
foreach ($b in 'cuda','vulkan') {
    $env:ANIMA_PROFILE = "artifacts/new-$b.json"
    & $cli benchmark --backend $b --precision auto --batch-size 2 --output "artifacts/new-$b.png" @flags
    if ($LASTEXITCODE) { throw "benchmark failed on $b" }
}
Remove-Item Env:ANIMA_PROFILE
& $py -I -B tools/profile_report.py --skip 1 --out artifacts/new-ranks artifacts/new-cuda.json artifacts/new-vulkan.json
```

`rankings.csv` 按实际命令、内核和形状统计。`gpu_stages.csv` 汇总每个阶段的设备时间，区分上传、执行和读回。`rankings.json` 分开列出主机计时、阶段墙钟和 GPU 区间。分配、提交和同步时间可能重叠。事件会影响提交节奏，因此单张 GPU 区间只用于选择优化，整图结果使用关闭分析器的[独立冷热进程](precision-benchmark.md)。未直接测量硬件级 SM 占用率、缓存命中、显存总带宽、warp 停顿或 Tensor Core 利用率。传输字节数指显式拷贝。

## 注意力实验

每个数据点为一张图的对应 GPU 区间总毫秒数，包含该阶段的 KV 打包或扫描。A4 已采用合批 CFG 和尾块检查。A5 另含混合 RMS 归约修正。A6 是和 A5 对照的布局优化，在 Vulkan 进程显式启用分块实现。

| 设备与阶段 | A4 | A5 | A6 |
|---|---:|---:|---:|
| CUDA 自注意力 | 287.60 | 284.57 | 187.89 |
| CUDA 交叉注意力 | 28.70 | 28.53 | 28.61 |
| Vulkan 自注意力 | 871.71 | 867.55 | 208.02 |
| Vulkan 交叉注意力 | 211.50 | 60.63 | 43.81 |

1. A4 中 Vulkan 的每个查询块都检查了 512 个键。A5 先按批次和头检查一次 K 与 V，再将活跃范围交给所有查询块，扫描和计算之间保留 GPU 写后读屏障。逻辑上的零分数仍参与最大值和分母。对 32、128 等边界比较了强制稠密和稀疏输入。
2. A5 中自注意力分别占 CUDA 和 Vulkan 设备时间的 22.4% 和 37.2%。A6 在 CUDA 上将 128 维 K 与 V 按 MMA 操作数顺序打包。Vulkan 把 16 列分块后的 K 和 V 交给协作矩阵，查询矩阵和输出累加器保存在子组片段中。两种实现每次额外需要约 `4 × batch × keys × heads × dim` 字节的临时空间，Vulkan 在 512 键时还存储尾部标志。非整齐尺寸保留原有 GPU 路径。
3. 对 A5 和 A6 的同一合批样例，逐项比较了每个后端的 65 个二进制输出，包括额外诊断层。各自的差异数均为零。Vulkan 在 NVIDIA 且满足协作矩阵条件时采用新布局，`ANIMA_VULKAN_STREAM=0` 可关闭。A6 的独立冷热工具清除了开发环境开关，因此 `artifacts/mp-bench-tiles` 里的 Vulkan 用的是原布局。保留这次数据作对照。
4. A6 后排名变化如下。[设备分组数据](benchmark/mp-gpu.csv)含各版全部阶段。下一步应优先检查 MLP 的两次矩阵乘法、GELU 和 QKV 投影。VAE 的[独立计时](vae-benchmark.md)与上游无关。

| 顺位 | CUDA | 区间 ms | 占比 | Vulkan | 区间 ms | 占比 |
|---|---|---:|---:|---|---:|---:|
| 1 | MLP | 336.7 | 28.27% | MLP | 642.6 | 37.04% |
| 2 | 自注意力 | 187.9 | 15.78% | 自注意力 QKV | 301.5 | 17.38% |
| 3 | 自注意力 QKV | 170.1 | 14.29% | 自注意力 | 208.0 | 11.99% |
| 4 | 时间调制 | 124.8 | 10.48% | 注意力输出投影 | 174.6 | 10.06% |
| 5 | 注意力输出投影 | 104.3 | 8.76% | 交叉注意力 QKV | 114.5 | 6.60% |

## 数值边界

A8 独立改变了 softmax 的求和与除法。对待验收模式应同时查看[全部节点](mixed-matrix.md)。速度数据不能代替数值验收。真实 Forge 缺省 BF16 与 SageAttention 对应的原生路径、完整去噪 CUDA Graph、跨设备吞吐量、未采集的硬件计数器和全尺寸矩阵仍待验证。

## 关闭分析器后的整图延迟

A8 为切换 Qwen 旋转和 cuBLASLt 偏置投影之前的测量。独立进程的 `stderr.log` 确认 Vulkan 实际使用了分块 KV，CUDA 选择 MMA 内核。每端 3 个独立进程，最后一个进程在首图后预热 3 张，再连续生成 10 张。复用 `artifacts/mp-bench-forge` 内原始 Forge 冷热数据，未将波动较大的末两张剔除。详细分布、各段和峰值见 [A8 CSV](benchmark/mp-v8.csv)，环境开关未传入的试验见 [A6 CSV](benchmark/mp-tiles.csv)。

| 指标 | Forge 显式 FP16 | CUDA Auto | Vulkan Auto |
|---|---:|---:|---:|
| 首张 PNG 进程墙钟中位 s | 13.309 | 5.328 | 8.410 |
| 首图纯推理中位 s | 3.217 | 3.136 | 7.895 |
| 热纯推理均值 s | 1.152 | 1.111 | 1.895 |
| 热纯推理中位 s | 1.001 | 1.106 | 1.891 |
| 热 P90 / P95 s | 1.771 / 1.813 | 1.118 / 1.140 | 1.907 / 1.922 |
| 热标准差 s | 0.335 | 0.018 | 0.016 |
| 热最小 / 最大 s | 0.910 / 1.856 | 1.097 / 1.162 | 1.876 / 1.936 |
| 热去噪中位 it/s | 12.65 | 11.59 | 6.71 |
| 热引擎报告峰值中位 MiB | 5605 | 6547 | 7778 |

A4 到 A8 的热中位延迟分别变化约 −7.7% 和 −29.2%，包含了多个实现变动，单独的内核收益看上表中的设备区间。两次的阈值、图像尺寸和随机流保持不变。Forge 与原生端的显存分配统计边界不同，峰值不可直接相减。驱动采样和工作集分别见各进程的 `gpu.csv` 和 `host.csv`。本组仍有第 11、12 步超限，VAE 注意力和临时存储也有差异，不能作为同精度验收结论。
