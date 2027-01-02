# 40 块 ConvRot256 双分支诊断

适用于 512²、12 步 DPM++ 2M Normal、SM89、合批 CFG 的独立 Forge 默认采集。默认生成仍使用原有 INT8 存储和半精度乘数。显式 W8A8 的整网数据另见下文。这里的输入只来自首个去噪步的 block0。任何逐位结果都只说明这 16 个投影。

## 数据来源

使用原始 INT8 权重目录中 640 个 TensorWiseINT8Layout 模块。每个矩阵的缩放为每个输出通道一个 FP32 值。模型中的描述指定 `int8_tensorwise`、`convrot=true`、`convrot_groupsize=256`。采集和回放均需空目录。执行前将 `$forge`、`$py` 指向原始安装和对应 Python，并将所有缓存及临时文件放在 K 盘。

```powershell
$model = "$forge/models/Stable-diffusion/Anima-2.9B-preview-v1_int8_convrot.safetensors"
& $py -I -B tools/forge_precision.py --forge $forge --model $model --profile default --dispatch --sage --block-inputs --out "$run/int8"
& $py -I -B tools/check_block_inputs.py "$run/int8" --require-sage
& $py -I -B tools/convrot_block.py "$run/int8" --out "$run/replay"
& $py -I -B tools/convrot_block.py "$run/int8" --verify "$run/replay"
cargo run --release --locked -p anima-cuda --example check_convrot -- $model "$run/int8" "$run/replay"
```

实采 `artifacts/a81/int8`，正负分支顺序为 [1, 0]。完整 Forge 参考有 67 个节点，另验 81 个双支块张量、52 个既有诊断节点和 8 个 Sage 输入输出。RGB SHA256 为 `03ac308d8c78a5a111a3350d340fe23d17900a866a7860df128df9d466559f5e`。采集环境为 RTX 4080 SUPER、驱动 621.14、Torch 2.10.0+cu130、Comfy Kitchen 0.2.45。

## 比较方式

- 三处调制的两层投影各用两行，第一层读取 modulation.0，第二层读取 modulation.1。自注意力和交叉注意力各保留 Q、K、V 和输出投影的真实输入。MLP 第二层使用激活后的张量。
- 固定输入回放调用安装的 CUDA ConvRot64 量化器，组长 256。整数点积由 Torch 的 `_int_mm` 另算。两行调制矩阵仅在此整数诊断中右侧不变、左侧补零行至 32，评分限最初两行。首次尝试补至 16，因底层要求 M 严格大于 16 中止，保留 `replay-int8.log`。
- Rust 探针从原始 BF16 输入独立生成激活字节与行比例。两行使用 dp4a，其余十个投影使用 cuBLASLt TN 的 INT8 乘数与 INT32 累加。输出量化及还原过程从不读取参考中间值。程序逐项统计激活字节、行比例位型、整数点积、BF16 输出位型的差异。
- 三种 FP32 缩放次序分别是先乘激活比例再乘权重比例、反序、先合并两比例再乘整数点积。保留全部计数。每个分支族须有一种次序对其全部投影成立，不能按单个矩阵挑选最小误差。

## A83 固定输入结果

独立回放通过全部 16 个投影，重新读取核对模型、采集清单、原始张量和整数参考的 SHA256。第一次原生试验保存在 `artifacts/a81/convrot-a.log`，两个分支族分别有 1896 和 3717442 个量化元素不同，最早出现在第一处调制的第一层。检查同一输入的组内旋转、行峰值和量化断点后修正了以下运算。

1. 四遍步长依次为 1、4、16、64。每一输出按原顺序有符号逐项加减。先求和再减两倍负项会改变 FP32 尾数。
2. 归一化峰值乘以单精度 1/127，缩放下限 1e-30，另保留这份 FP32 比例用于还原。旋转值和除数先各舍入到 BF16，商再次舍入到 BF16，随后做最近偶数取整，范围 −128 至 127。
3. 第二次实卡运行 `convrot-b.log` 中 6 个两行投影与 10 个大投影的激活、比例、INT32 点积、先乘激活比例再乘权重比例的 BF16 输出全部位差为零。大投影的反序与先合并比例分别有 226、251 个元素不同。小投影三种都相等，这组输入不能区分其真实还原次序。

## A86 原生 W8A8 整网

仅限 SM89、40 层 ConvRot256、512×512、合批 CFG、High、无 LoRA，显式指定 `--precision auto --attention sage-int8 --memory high`。加载器逐块核验 640 组有符号权重、行比例和量化描述、160 个归一化权重。引擎在两行投影用 dp4a，在大矩阵用 cuBLASLt INT8 TN，二者都用 INT32 累加。嵌入、末端投影及 VAE 使用 BF16，采样器使用 FP32。未更改默认 Auto、显式 FP16 或 Precise 路由。

### 自由采样

K 盘实验记录为 `artifacts/a81`，原生矩阵保存在 `artifacts/a86-e`。三组都由两端独立运行，初始种子 1234。原生输入诊断程序独立复现网格和 30 次抽取。首块诊断与正式采样使用相同量化和整数内核。未向生成过程注入参考中间值。

|求解器|步数|逐字节相同节点|相同 latent|随机抽取|RGB SHA256 前 16 位|
|---|---:|---:|---:|---:|---|
|DPM++ 2M Normal|12|67/67|12|1|03ac308d8c78a5a1|
|Euler Uniform|20|75/75|20|1|919241ed990cb5fe|
|Euler A Simple|28|83/83|28|28|e24d3480373e17af|

[逐节点 CSV](benchmark/convrot-a86-metrics.csv)包含真实出图前的全部评测节点。实卡 `convrot_cache` 另外检查重复生成、换词、取消、拒绝 768²、拒绝 LoRA 及恢复后原图一致。旧 Uniform 实验曾在 Euler 第九步出现偏差，见 A87 的双网格修复。共享构建目录导致的旧库拒绝与第一次诊断的 CUDA 流归属错误均保留在本地。回归使用独立 target。

### 同卡配对

RTX 4080 SUPER，模型 SHA256 为 `cfb6ee2dde085de2b1c52b3fbe098dbc8c9ebd24f290c59755ab2c5f9291d396`。命令为 `tools/precision_bench.py --paired-requests --attention sage-int8 --memory high --solver dpmpp-2m`，两端各三次独立冷启动、三次预热、十次热请求。顺序为 Forge/CUDA、CUDA/Forge、Forge/CUDA。每对 CPU RNG 和 RGB 字节一致，冷请求双方均为零命中，预热和热请求双方均为两次条件命中。

以准备好的 API 调用至返回主机 RGB 为界，单位为秒。首张 PNG 另从进程启动计，包含初始化。所有 10 对热请求 CUDA 耗时均较低。

|热请求|均值|中位|P90|P95|总体标准差|最小|最大|
|---|---:|---:|---:|---:|---:|---:|---:|
|Forge|1.42857|1.41980|1.45660|1.45950|0.01667|1.41512|1.46240|
|CUDA|1.21388|1.21094|1.23245|1.23652|0.01410|1.19386|1.24059|

热中位耗时比 0.85290。冷请求中位为 3.577 和 3.367 秒，启动至首张 PNG 中位为 12.814 和 6.561 秒。连续进程整卡峰值为 5683 和 6629 MiB，进程 RSS 峰值为 4692 和 4596 MiB。Forge 与 CUDA 各自的内部峰值统计不等价。原生 VAE 热中位耗时更高，29.08 ms 对 23.29 ms。内存管理、内部计时器与内核实现不同，报告保留 `strict_comparison=false`。仅此请求配置获得性能数据。

[逐次配对](benchmark/convrot-a86-requests.csv)和[分段统计](benchmark/convrot-a86-summary.csv)对应本地 `paired86-e/paired-requests.json`，SHA256 为 `d03ac6d30de35b8399266ff517c85dd6bbf27f0e794ccc58a213e392c766fa09`。原生二进制 SHA256 为 `ed132920b9d18bca8e54c532e2a7daeecad1b6d91a2dcd08c540214b673ec904`。

```powershell
& $py -I -B tools/mixed_matrix.py --references $run --cases int8 int8-euler-20 int8-euler-a-28 --devices cuda --sage-int8 --exe $exe --inputs $inputs --out $fresh
cargo test --release --locked -p anima-cli --test sage_cache convrot_cache -- --ignored --test-threads 1
```

### 独立包附加检查

构建包含 W8A8 的开发包后，对 `tools/check-package.ps1` 另传 `-SageInt8Reference "$run/int8"`，保留原来的 `-ExactSteps`、`-SageReference` 和 `-Sage40Reference`。检查器单独核对 A86 的 RGB8 和 HWC FP32 哈希，拒绝两种 40 层参考互换。双端包和 CUDA-only 各须通过全部 67 个节点和实际执行计划检查。A87 早于该功能。
