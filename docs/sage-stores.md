# A81 SM89 SageAttention 写入优化

[23 条 Auto 轨迹](benchmark/sage-a81-regression.csv)在 28 层标准、40 层 2.9B 与社区模型、单个及多个 LoRA、四组大图共 1481 个节点逐字节一致。包含每一步的 396 个 latent 和最终 RGB。134 次随机抽取独立核对，不注入参考中间值。

## 路径和检查

在 Rust 生成的生产 PTX 中，K 平滑后仍按相同次序舍入和量化，只省略居中 BF16 张量的全局写入。诊断时先检查生产内核实际生成的 K、比例、注意力输出，再单独重算居中值。仅对由首轮内核完整写入的缓冲区省去清零。未改动 Precise、精度选择、允许的形状或缓存命中条件。

RTX 4080 SUPER 实卡通过 CUDA 库 15 项，包括零 V。固定输入 [62 组](benchmark/sage-a81-check.csv)及[大图 6 组](benchmark/sage-a81-check-large.csv)各保留 9 项位差，612 项全等。逐项运行日志留在本机 `artifacts/a81` 的 check 与 check-large。

## 性能

用相同 28 层模型和 DPM++ 2M Normal、1024²、12 步、CFG 4、高显存、显式 Sage、CPU 种子 1234 开始。两次 `tools/sage_lt_pair.py --same-plan` 分别以基线和候选为首个进程。两侧均为 TN、首个启发式算法、共享 32 MiB、beta=0。每轮每侧三次独立启动，末进程首图后另做三次预热、十次正式热图。下表为请求至主机 RGB 的中位数，排除 PNG 与 RGB 文件写入。共 32 对逐字节一致，重复冷启动使用相同种子，每轮有 14 个不同 RGB。

|先运行|基线热图 ms|候选热图 ms|耗时变化|候选更快|冷启动到首张 PNG 中位 s|连续进程整卡采样峰值 MiB|
|---|---:|---:|---:|---:|---:|---:|
|基线|3288.16|3257.53|−0.93%|8/10|9.021 → 9.678|9509 → 10127|
|候选|3260.95|3175.12|−2.63%|8/10|9.027 → 9.004|8994 → 9435|

两轮去噪中位时间均下降，VAE 中位时间均上升约 0.7 ms。引擎记录的峰值均为 6001.85 MiB，整卡数值含其他系统占用。没有证据表明冷启动或内存改善。不同进程仍共享系统页缓存和驱动缓存。基线来自 e2bfac5，候选基于 aecc18c 的 0a8408e，另含未在本次稠密模型上使用的 INT8 加载校验。仅用于原生 A/B。

另以 Auto 启动 CUDA Event 剖析，第二图 336 次自注意力 K 量化合计在 768² 从 22.65 降至 5.13 ms，在 1024² 从 38.37 降至 23.94 ms。对应整图请求耗时为 1759.04 → 1720.93 ms 和 3333.13 → 3389.95 ms。后者变慢。每个尺寸仅两张图，剖析会增加开销。用正式冷热分布判断整图表现。

原始对照报告位于 `artifacts/a81/cuda-pair` 与 `cuda-pair-reverse`。另见[分布](benchmark/sage-a81-summary.csv)、[配对](benchmark/sage-a81-pairs.csv)、[差值](benchmark/sage-a81-deltas.csv)、[每图](benchmark/sage-a81-images.csv)、[每步](benchmark/sage-a81-steps.csv)、[设备事件](benchmark/sage-a81-profile-events.csv)和[剖析来源](benchmark/sage-a81-profile-sources.csv)。
