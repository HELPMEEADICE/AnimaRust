# 性能与资源

[A97 配对结果](sage-text-memory.md)包含 `tools/sage_text_switch.py` 换词后立即重复同一种子的测试，以及 `tools/sage_lt_pair.py --same-plan --compact-text` 的 1024² 测试。两端都是原生程序，独立 Forge 首种子校验仅用于核对输出。

## 单独测量 BF16 Wan 解码

在待测的两个版本分别用 `cargo build --locked --release -p anima-cuda --example check_sage` 构建，记录编译特性并分别保存程序。使用下列命令，两个输出目录必须是新目录。参考目录为独立 Forge 的 512² 或四种大图 DPM++ 2M / Normal、12 步、无 LoRA 基线。

```powershell
& $py -I -B tools/sage_vae_pair.py --reference $capture --baseline $original --candidate $candidate --out "$r/decoder-forward"
& $py -I -B tools/sage_vae_pair.py --reference $capture --baseline $original --candidate $candidate --out "$r/decoder-reverse" --candidate-first
```

工具先用 `verify_source` 检查模型、源码和输入，校验独立 RGB 摘要。每方三次独立进程，逐轮轮换启动次序，最后一个进程在首次解码后预热三次、正式重复十次。计时从调用 `decode_latent` 到得到主机 FP32 图像，包括输入校验与回读，排除进程初始化、模型打开、逐字检查、RGB 量化和 PNG。冷样本包含首次使用的解码权重加载。每次重复都与该进程第一张按浮点位模式比较，每个进程的第一张另查 Forge 的 VAE、RGB 原始文件和原生 PNG 像素。输出含配置、进程、逐次计时和分布统计。整卡峰值来自采样。该工具只测原生解码，不能推断整网耗时或 Forge 速度。

[A88 独立 INT8 剖析](release-a88.md)中第二张图 5840 个 ConvRot256 投影区间共 951.83 ms。MLP 两个投影共 448.57 ms。时间包含量化和还原，不能当作纯整数 GEMM 耗时。

[同机 Forge Neo 与 A81](sage-stores.md)的 1024² 热请求中位耗时比为 0.96187，冷请求比值较高，整卡峰值增加 2268 MiB。

[A86 INT8 配对](convrot-block.md) 在 512²、12 步 DPM++ 2M 下热请求中位数为 Forge 1.420 秒、CUDA 1.211 秒。连续进程整卡峰值增加 946 MiB。

[A81 原生双向测试](sage-stores.md)使用相同的 cuBLASLt 计划，32 对 RGB 全等。正向冷启动首图变慢，两个方向均未观察到整卡峰值下降。

## 混合精度实测

[A81 Vulkan 复测](vulkan-epilogues.md)记录开关顺序反转后的 64 张图和 768 步，计时截至主机 RGB。CUDA 内核配对另可为 `tools/sage_lt_pair.py` 指定 `--same-plan`，要求两侧均报告相同的默认 Lt 计划。原 tile 19 对照及离线复审仍按原命令验证。

[Forge 默认 BF16 与 CUDA Auto 的四轮对照](sage-performance.md)使用 3 个独立进程、3 次预热和每组 10 或 20 次正式热运行。标准版 512² 的 DPM++ 2M 复测中位数分别为 864.071 和 789.145 ms。两端相同种子及首图像素通过，计时接口和显存分配仍有差异。A49 另做了[缓冲区复用对照](performance-optimization.md)，不把不同版本的时间合并。

[A68s 大图配对请求](paired-performance.md)逐张核对 32 对 BF16/Sage RGB 与原生随机数流。768² 与 1024² 的 CUDA 热请求中位耗时分别为 1772.468 与 3387.885 ms，同组 Forge 为 1759.071 与 3261.989 ms。此处计到主机 RGB，排除写盘。详表含缓存、计时和显存差异。

当前参考配置、冷启动、预热、正式热运行和原始分布见[独立进程基准](precision-benchmark.md)。另有[单独解码](vae-benchmark.md)与[设备计时](performance-optimization.md)。下文旧结果按当时版本和精度解释。

## 完整应用同参数实测

RTX 4080 SUPER，同一标准版 BF16 文件、Qwen3 0.6B 和 Qwen Image VAE。512×512、12 步、CFG 4、shift 1，单图、无 LoRA。红色木屋湖景提示与负面词保持一致。每种配置先生成种子 1234，再连续生成 1235、1236。表中为后两张的**单张时间均值**，括号内为去噪迭代次数每秒。热运行复用条件缓存，不计 PNG 写盘。每个程序单独使用显卡。固定次序且热样本只有两个，差距较小时需要增加样本复测。

| 引擎 | Euler / Uniform | Euler A / Simple | DPM++ 2M / Normal |
|---|---:|---:|---:|
| Forge Neo，合并 CFG | 0.883 s (14.19) | 0.913 s (13.68) | 0.895 s (13.96) |
| Forge Neo，串行 CFG | 1.033 s (12.03) | 1.107 s (11.20) | 1.081 s (11.57) |
| ComfyUI | 未测 | 0.922 s (13.50) | 0.929 s (13.39) |
| AnimaRust CUDA | 1.395 s (9.36) | 1.407 s (9.28) | 1.409 s (9.28) |
| AnimaRust Vulkan 快速 | 3.159 s (4.01) | 3.135 s (4.05) | 3.187 s (3.99) |
| AnimaRust Vulkan 精确 | 4.212 s (2.99) | 4.369 s (2.90) | 4.426 s (2.84) |

[逐张数据](benchmark/round2.csv)包含每个阶段、峰值显存和进程峰值工作集。CUDA 运行的是 0fba718 等价的嵌入 PTX 构建，Vulkan 快速为 4da8e1d，精确为 5cf264e。CLI 自动模式在本卡对 Euler 使用快速路径，对 Euler A 和 DPM++ 2M 使用精确路径。精确路径的采样器误差见[轨迹测试](solver-matrix.md)。CUDA 关闭 KV 尾部优化时，三种采样器的平均热去噪分别为 1.506、1.424、1.430 秒，优化后为 1.282、1.293、1.294 秒。Vulkan 相同构建的新旧矩阵内核对照见 [Vulkan 实测](vulkan.md)。

DPM++ 2M 的首次调用和热运行分项如下。原生首图计入创建引擎到首次 PNG 落盘，Python 端用初始化、加载、首次处理和 PNG 四段之和，不含解释器启动或隔离副本准备。设备内存的口径不同，原生按引擎缓冲区计数，PyTorch 按分配器已分配量计数。表中不包含驱动上下文本身。

| 实现 | 首图 s | 热去噪 s | 热 VAE s | 设备分配峰值 MiB | 峰值工作集 MiB |
|---|---:|---:|---:|---:|---:|
| Forge 合并 CFG | 13.006 | 0.860 | 0.024 | 5603 | 11127 |
| ComfyUI | 9.169 | 0.896 | 0.033 | 5733 | 8826 |
| CUDA | 3.460 | 1.294 | 0.109 | 5413 | 5614 |
| Vulkan 快速 | 7.817 | 3.004 | 0.181 | 6710 | 5164 |
| Vulkan 精确 | 9.546 | 4.229 | 0.196 | 6710 | 5159 |

原生两端的投影使用 FP16 乘数、FP32 累加与激活。VAE 保持 FP32。Forge 的注意力、MLP 和解码器包含 FP16 运算，ComfyUI 的 Qwen 使用 BF16。ComfyUI 的 Euler A 使用自己的祖先噪声流。三方的参数、网格和输入模型一致，内部精度与随机流并不完全相同，因此表格仅衡量各应用实际等待时间。严格数值回归使用单独的同精度网络参考。完整应用的原始输入、时间步检查和配置见 [Forge Euler](forge-benchmark.md)、[Forge 两种采样器](forge-solvers.md)、[ComfyUI](comfy-benchmark.md)。

```powershell
foreach ($name in "euler","euler-a","dpmpp-2m") {
    ./tools/benchmark.ps1 -Models $models -Exe $cli -Directory "artifacts/perf/$name" -Cases cuda,vulkan -Count 3 -Solver $name -VulkanFast
    ./tools/benchmark.ps1 -Models $models -Exe $cli -Directory "artifacts/precise/$name" -Cases vulkan -Count 3 -Solver $name -VulkanPrecise
}
python -B tools/benchmark_report.py --comfy docs/benchmark --native CUDA artifacts/perf cuda --native Vulkan artifacts/perf vulkan --native Vulkan-precise artifacts/precise vulkan --output artifacts/perf/summary.csv
```

## 初次同卡基准

Windows x86_64，RTX 4080 SUPER，驱动 621.14，设备报告 32760 MiB。Rust 1.97.0 GNU release，CUDA 12.6。标准版 BF16 权重、Qwen3 0.6B、Qwen Image VAE，512×512，Euler / Uniform，12 步、CFG 4、shift 1。参考脚本取本机 Forge 网络定义，使用 PyTorch 2.10.0+cu130 的 SDPA、FP16 GEMM 乘数和 FP32 累加。原生使用同类型乘数和累加。

每个原生程序从新进程启动，文件系统可有缓存。三张连续生成的种子为 1234、1235、1236，正负提示相同。首张保存 PNG。后两张复用条件、不写 PNG，表内热运行取两次平均。CPU 端读进程的峰值工作集。首张迭代时间包含首次按需载入相应阶段的权重，故不能用它代替稳态迭代速度。

| 计量 | CUDA | Vulkan 通用 | Forge 组件参考 |
| --- | ---: | ---: | ---: |
| 建引擎及打开权重目录 s | 0.826 | 0.509 | 3.969 |
| 首张文本条件 s | 0.483 | 0.948 | 0.674 |
| 首张去噪 s | 2.844 | 15.820 | 1.466 |
| 首张 VAE s | 0.201 | 0.353 | 0.147 |
| 启动到首张写入 s | 4.402 | 17.679 | 未按此口径测量 |
| 热运行去噪 s | 1.633 | 12.391 | 未测 |
| 热运行 it/s | 7.35 | 0.97 | 未测 |
| 热运行整张 s | 1.761 | 12.642 | 未测 |
| 进程峰值工作集 MiB | 5634 | 5155 | 未测 |
| 后端跟踪分配峰值 MiB | 5413 | 6711 | 6192 |

这里的 Python 数值来自一次独立的组件对照，未启动 Forge WebUI 或 ComfyUI。PyTorch 在计时前后同步设备并记录 allocator 峰值。加载器分配策略、编译库版本和磁盘缓存不同，CUDA 峰值按活跃设备缓冲及命令暂存统计，不计驱动、cuBLAS 工作区和分配池保留的空闲块。Vulkan 统计包括设备池与上传暂存。因此这些列不能直接用来声称比另一个引擎节省了多少显存。缺少完整 WebUI 端到端基准和多轮统计置信区间。

## 已测优化

- 在同一构建上比较 512² 12 步：原 CUDA 在线 softmax 两张热去噪分别为 4.829 和 4.813 秒，采用 64 MiB 上限的分块 cuBLAS 路径后为 1.603 和 1.585 秒。两者保持 FP32 分数和 softmax。后者通过逐层数值检查，成为较长非因果、等头数注意力的默认路径。环境变量 `ANIMA_ONLINE_ATTENTION=1` 可复测前一路径。
- 高显存策略缓存交叉注意力 K/V。最终版本 CUDA 的热运行在上述小样本上与无 K/V 缓存的切片路径接近，未建立确定的额外提速。Vulkan 通用路径在此前构建实测约 13.11 秒热去噪。显存紧张时可用 normal 关闭跨步缓存并释放阶段权重。
- CUDA 使用固定页上传及设备端 BF16 转换。关闭事件跟踪曾导致重复上传时文本输出失真，已恢复同步事件并加入连续复用同一暂存槽的回归测试。
- CUDA INT8 模型的真实逐层验收峰值约 4442 MiB，未量化 2.9B 约 7075 MiB。Vulkan 的两项为 5660 和 8293 MiB。这里均含逐层读回，按后端定义计数。

## 新版连续生成

a006021 对应的嵌入 PTX 双端构建，以默认 CUDA 和默认 Vulkan 分别在一个进程中连续生成 100 张。分辨率 256²，Euler / Uniform，4 步，CFG 4，种子从 1234 到 1333。逐张解码后计算 RGB 摘要，两组各有 100 种不同的像素序列。CUDA 运行期间同时进行了其他验收，计时不用于吞吐量对比。

| 后端 | 逐图结束分配 MiB | 最高分配 MiB | 工作集前段 / 末段 MiB | 私有字节前段 / 末段 MiB |
|---|---:|---:|---:|---:|
| [CUDA](benchmark/round2-memory-cuda.csv) | 4818.31 | 5289.50 | 5610.95 / 5610.95 | 7008.96 / 6928.76 |
| [Vulkan](benchmark/round2-memory-vulkan.csv) | 5329.91 | 6366.92 | 5167.95 / 5170.16 | 7880.67 / 7882.70 |

进程指标取目录里已有 10–19 张及 90–99 张 PNG 时所采样的中位数。设备存活分配在每个后端的 100 次返回点均恒定。此测试不能排除更长运行或其他模型的资源泄漏。用 `tools/stress.ps1` 分别输出两个目录，再运行 `python -B tools/check_stress.py <CUDA目录> <Vulkan目录>` 复核。

## 初次稳定性与 LoRA

独立 CUDA 进程，自动显存策略，标准版 256×256、4 步，seed 1234 至 1333。连续写出 100 个 SHA256 各不相同的 PNG。每张结束时的活跃显存始终为 4818.31 MiB，最高为 5286.50 MiB。每 200 ms 采集一次 Windows 进程内存，写出第 10–19 张时工作集和私有字节中位数分别为 5629.90 和 7445.07 MiB，第 90–99 张时分别为 5629.92 和 7445.06 MiB。这个区间没有观察到随张数持续增长的分配，不能据此排除所有长期泄漏。

同一引擎在 256×192、3 步下先后启用 0 权重、两个风格适配器（1.1、−0.35），重复三轮加载、无效输入检查与卸载。两后端每次卸载后与原始像素一致，trim 后跟踪分配回到基线。每轮加载并上传两个适配器耗时 CUDA 484/390/447 ms、Vulkan 492/397/412 ms。FP16 合并与实时低秩分支的 8 位 RGB 平均绝对差分别为 0.032 和 0.037。两次合并含绘制耗时分别约 7.05 和 9.99 秒。这一测试有并发负载，计时供诊断。

低显存验证使用 256×192、2 步、括号加权提示与 0.5 LoRA。CUDA low 与 cpu-offload 的 PNG 逐字节相等。相对 normal，最大通道差 1、MAE 0.0372。低显存 VAE 降低 im2col 分块容量，GEMM 行数会相应变化。未在物理 6/8/12/16/22/24 GB 独显上做容量验收。

## 复现

```powershell
$models = 'G:\sd-webui-forge-neo-aki-v1\sd-webui-forge-classic\models'
./tools/benchmark.ps1 -Models $models -Cases cuda,vulkan
./tools/stress.ps1 -Models $models -Out artifacts/new-stress
```

[计时与常驻分配](benchmark/timing.csv)及[连续生成抽样](benchmark/memory.csv)为真实原始采集值。对照命令见[数值验证](numerical-validation.md)，性能基准给参考脚本添加 `--benchmark`，原生使用 `benchmark`，均关闭中间转储。

## 补充设备记录

Vulkan 独立构建按相同的 256²、4 步和 seed 序列连续生成了 100 张。每张结束时跟踪的分配均为 5330.19 MiB，峰值为 6367.77 MiB。输出第 10–19 张与第 90–99 张的进程工作集中位数为 5167.83 / 5166.84 MiB，私有字节中位数为 7851.54 / 7849.83 MiB，详见 [Vulkan 采样](benchmark/memory-vulkan.csv)。两次稳定性测试各自按解码像素去重均得到 100 张。复现可使用 `./tools/stress.ps1 -Models $models -Backend vulkan -Out artifacts/new-vk-stress`。

可选的 Vulkan cooperative-matrix 构建最初在驱动异步编译中崩溃，修复后仅对完整的 64×64 块启用半精度协作矩阵。[修复后计时](benchmark/cooperative.csv)记录的两次热去噪为 6.704 与 8.866 秒。存在并行编译负载，故只作补充测试。通用 GPU 内核仍是默认路径。

## 压缩存储实测

加入 GPU FP8 路径后，重新用同一双后端版本在 RTX 4080 SUPER 上执行 512² 逐层验证。表内为引擎跟踪的分配峰值，单位 MiB。除 Turbo 外均为 12 步 Euler、CFG 4、seed 1234。含验证转储，和进程实际显存占用存在差别。

| 底模 | CUDA | Vulkan |
| --- | ---: | ---: |
| 标准版 BF16 | 5412.6 | 6709.0 |
| 标准版 E4M3FN | 3915.1 | 5211.6 |
| 标准版 E4M3FN 加 0.6 LoRA | 4002.6 | 5299.2 |
| 标准版 Q4_K_S | 2679.4 | 3975.8 |
| 2.9B BF16 | 7106.6 | 8293.0 |
| 2.9B ConvRot INT8 | 4497.6 | 5660.3 |
| 三合一 Turbo GGUF 加 0.35 LoRA，8 步 CFG 1 | 2493.1 | 3790.6 |

标准版 FP8 相对 BF16 在两端各少约 1497 MiB。FP8 常驻设备的矩阵保留原字节和行缩放。CUDA 按矩阵临时解码并执行 cuBLAS，Vulkan 在 GPU 分块计算内转换。两者使用 FP16 乘数、FP32 累加。该轮有并行测试，因此未将运行时间作为吞吐量样本。
## SM89 BF16 与 SageAttention2

`artifacts/mp/large/sage-bench-02` 实际对照 Forge 默认设置与 A35 CUDA 显式 Sage。RTX 4080 SUPER，驱动 621.14，标准版、512²、12 步 DPM++ 2M Normal，CFG 4，shift 1，条件合批，标准小屋提示，CPU 种子 1234 起，连续请求自动递增。校验权重哈希、14 份随机流、sigma 网格及两侧实际配置。两个程序交替运行，三次独立冷启动，第三次首张之后预热 3 张再取 10 张。单独保存全图的 A35 运行不计入时间。

| 热推理（秒） | 均值 | 中位 | P90 | P95 | 总体标准差 | 最小 | 最大 |
|---|---:|---:|---:|---:|---:|---:|---:|
| forge | 0.854503 | 0.855654 | 0.870258 | 0.875128 | 0.014176 | 0.826278 | 0.879998 |
| cuda | 0.858050 | 0.857537 | 0.866685 | 0.866940 | 0.005540 | 0.850705 | 0.867195 |
进程启动至首个 PNG 的中位数为 Forge 13.373 s、CUDA 6.412 s。热去噪中位数 819.02 / 820.51 ms，热解码 23.80 / 31.59 ms，热文本 0.073 / 3.83 ms。连续进程观测的整卡显存峰值 6812 / 7440 MiB，进程 RSS 峰值约 5728 / 5634 MiB，GPU 最高温度 67.09 / 67.14 °C，最高频率均为 2805 MHz。OS 页缓存可能已热。驱动占用包括桌面，内部分配统计口径不同。A35 CLI 对工作区的说明已在 `442a0f3` 更正。

`strict_comparison=false`。Forge 使用 process_images 到最终同步的墙钟，Rust 计 Engine.generate。阶段时间分别用 CUDA 事件与墙钟，提示缓存、内存分配和 VAE 归约不同。这组中位数相差约 0.22%，不能据此断言领先。[各项统计](benchmark/sage-a35-summary.csv)、[逐图](benchmark/sage-a35-images.csv)、[逐步](benchmark/sage-a35-steps.csv)、[单独 PNG 复测](benchmark/sage-images-a35.csv)。原始 JSON 和 GPU 采样保留在本地。

```powershell
& $py -I -B tools/precision_bench.py --forge $forge --exe $exe --inputs target/release/examples/benchmark_inputs.exe --out $newDir --engines forge cuda --attention sage --forge-precision default --precision auto --memory high
```
官方 2.9B 的 [A54 BF16 Sage 冷热测量](sage-40-performance.md)包含三次独立启动和十张热图。512²、DPM++ 2M、12 步下，Forge 和 CUDA 的热推理中位数分别为 1200.465 和 1068.492 ms。缓存行为、计时范围和显存管理有差别，报告单列这些条件及 VAE 差距。
## A57 按请求逐张对照

使用独立的 `--paired-requests`，要求 SM89、28 层标准版、默认 Forge、CUDA Auto、CPU RNG、512²、合批 CFG 4、DPM++ 2M Normal、Shift 1、12 步。至少三次独立冷启动，最后一个进程在首张后预热三次并测量十次。运行时两个程序串行独占推理任务。示例在仓库根目录用 PowerShell 7，变量分别指向 Forge 自带 Python、Forge 根目录和待验证的原生 CLI。

```powershell
& $py -I -B tools/precision_bench.py --forge $forge --exe $cli --inputs target/release/examples/benchmark_inputs.exe --out artifacts/mp/large/sage-requests-new --paired-requests --attention auto
```

新字段 `request_rgb_s` 从已构造请求进入 process_images 或 Engine::generate 开始，直到主机端 RGB 图像返回。两边的内部调度和采样回调仍有差异。CLI 可通过 `benchmark --benchmark-rgb-dir <新目录>` 在该计时范围外逐张写入从 0 开始编号的 RGB8 文件。首次 PNG 和这些 RGB 文件的磁盘耗时会影响进程总时间，不能与关闭逐张记录时的总时间混算。保留原有 `inference_s`、逐步和阶段数据。

对照要求每个首图正负条件均未命中，后续全部命中。Rust 统计实际返回缓存的调用次数，Forge 记录与上次缓存对象的身份一致性。复核命令、种子、原生随机流、每张 RGB、输入哈希和实际精度。图片通过原阈值且字节相同、所有条件成立才给出配对热汇总。错误和单次数据写入 paired-requests.json 与 CSV。即使检查通过也保留 `strict_comparison=false`。
[首次配对复验](paired-performance.md)的 16 对 RGB 全部逐字节一致。10 张热图的请求中位数为 Forge 864.825 ms、CUDA 752.400 ms。详见[逐张与逐阶段统计](benchmark/sage-requests-a57.csv)。

[A62 的三组复测](paired-performance.md)使用同一份解压的双后端程序。标准版 Euler 20、2.9B Euler A 28、Silvermoon DPM++ 2M 12 在 512² 各测 3 次独立冷启动、3 张预热和 10 张连续热图。共 48 对图像逐字节一致，包含全部 480 对随机抽样。CUDA 热图中位数分别为 Forge 的 88.83%、90.18%、88.13%，连续进程整卡峰值分别高 854、1015、990 MiB。各阶段、样本和哈希见 [A62 CSV](benchmark/sage-requests-a62.csv)。不据此推断其他分辨率、硬件或原生 Vulkan 性能。

## 大图 Sage 配对

在配对命令加 `--paired-large --width 768 --height 768 --memory high --attention auto`。要求标准版 28 层、原始默认提示、首张 seed 1234、12 步 DPM++ 2M Normal、CFG 4、shift 1、无 LoRA、原生 CPU 随机流。仅接受大图参考中锁定的四种尺寸。每次首图 RGB 要额外通过独立 Forge 采样哈希，所有图按序验证随机流、时间网格、实际精度与缓存状态。默认 512² 门槛未变。

A68s 在 `artifacts/mp/nvme/sage-requests-a68s-768x768` 的 16 对请求均逐字节一致。独立冷启动三次的进程至首张 PNG 墙钟中位数分别为 CUDA 7.656 秒、Forge 13.621 秒。各三张预热后十张热图从请求准备完毕至主机 RGB 的中位数分别为 1772.468、1759.071 ms，CUDA / Forge 为 1.00762。去噪各 1691.994、1687.429 ms，VAE 各 69.537、49.522 ms。连续进程整卡峰值 8692、7034 MiB。两边缓存检查和请求边界与 512² 相同，内部管理与显存策略仍有差异。

## 非 GEMM 实验的尺寸配对

`tools/sage_lt_pair.py` 的默认参考尺寸仍是 1024×1024。对于两边 cuBLASLt 计划相同的实验，可以显式选择 768×768、832×1216 或 1216×832。参考目录必须来自对应尺寸的默认 Forge 大图采集，工具核对受信摘要、宽高方向、实际请求与两套原生执行计划。每个输出目录必须为空且尚未创建。归档复核从原始 argv 恢复尺寸，不接受人为覆盖。

```powershell
& $py -I -B tools/sage_lt_pair.py --same-plan --resolution 768 768 --baseline $base --candidate $candidate --reference "$ref/bf16-768x768-01" --out $fresh
& $py -I -B tools/sage_lt_pair.py --audit-existing $fresh --out $audit
```

两边各三次独立启动、三次预热和十次热请求。反向另加 `--candidate-first` 并更换输出目录。这里只计原生程序间差异，独立 Forge 用于首个种子的 RGB 对照。不能据此推断相对 Forge 的性能。
