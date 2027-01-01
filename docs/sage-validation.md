# SM89 默认 Forge 精度的自由采样验证

对应历史提交 `ebf553a` 的原生 Rust/CUDA 开发探针 `check_sage`。在 RTX 4080 SUPER 上，标准版 512×512、12 步、无 LoRA 的 DPM++ 2M、Euler 和 Euler A 三组自由采样均通过 **55/55** 个节点，每组 **53/55** 逐字节一致。差异均在 VAE 和 RGB。DPM++ 2M 另有双分支、全步骤的 408 份 DiT 转储与 Forge 完全一致。

当时的探针需要 NVRTC、CUDA 驱动和 cuBLASLt。该记录仅覆盖此 SM89 开发程序，不代表正式 CLI、独立包、Vulkan 或其他显卡已通过。加载、即时编译、复制和诊断转储均会影响 `run.json` 的时间，不能把这些记录当作推理速度基准。

## 输入和精度

Forge Neo 2.34 使用本机缺省配置，PyTorch 2.10.0+cu130，SageAttention 2.2.0。模型为 `anima-base-v1.0.safetensors`，搭配 `qwen_3_06b_base.safetensors` 和 `qwen_image_vae.safetensors`。使用[采集工具](../tools/forge_precision.py)的默认湖边木屋正负提示，单图，CPU seed 1234，合批 CFG 4，顺序先负后正，shift 1。完整参数保存在各参考的 `manifest.json` 和各次自由采样的 `run.json`。

探针的 `--sample` 只读取请求 JSON 的 `args`，自行加载权重、分词、编码条件、生成初始噪声并连续求解。文本稠密权重从源类型直接升至 FP32。DiT 使用 BF16 投影、INT8 QK 和 E4M3 PV，按 [SageAttention 实测路径](forge-precision.md)计算。合并 CFG 和采样器按 FP32 计算。探针通过 Rust 的 CPU 随机流生成祖先增量，没有逐步注入参考 latent 或模型预测。

## 自由采样结果

以下目录均位于 `artifacts/mp/large`。样本 1 至 4 对照 `bf16-block-01`，样本 5 和 6 分别对照 `bf16-euler-01`、`bf16-euler-a-01`。用 [compare.py](../tools/compare.py) 从全部原始张量与 PNG 重新计算，六组指标和错误列表均与原 `check.json` 一致。沿用 [fp16-flow.json](../tools/fp16-flow.json) 全部阈值，PNG 解码结果逐项核对 `rgb.bin`。

| 运行目录 | 采样器 / 调度器 | 通过 | 逐字节一致 | VAE 相对 RMSE | RGB 最大绝对差 | PSNR dB | SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| bf-sample-1 | DPM++ 2M / Normal | 46/55 | 43/55 | 0.217942 | 253 | 22.770 | 0.833855 |
| bf-sample-2 | DPM++ 2M / Normal | 46/55 | 43/55 | 0.217942 | 253 | 22.770 | 0.833855 |
| bf-sample-3 | DPM++ 2M / Normal | 46/55 | 43/55 | 0.217909 | 253 | 22.767 | 0.833717 |
| bf-sample-4 | DPM++ 2M / Normal | 55/55 | 53/55 | 0.006317 | 23 | 52.328 | 0.998863 |
| bf-sample-5 | Euler / Uniform | 55/55 | 53/55 | 0.036404 | 80 | 38.085 | 0.985532 |
| bf-sample-6 | Euler A / Simple | 55/55 | 53/55 | 0.047131 | 74 | 36.346 | 0.977032 |

样本 1、2 的解码器使用 FP16 卷积和 FP32 注意力，样本 3 至 6 改用 BF16 卷积和 SDPA、FP32 累加。前三次采样均从第 3 步出现差异。第 3 至 5 步相对 RMSE 分别为 0.003334、0.010550、0.019081，仍通过。第 6 步升至 0.031835，余弦降至 0.999493。从第 6 至 12 步的 latent、VAE 和 RGB 共 9 项超限。第 12 步相对 RMSE 为 0.143840，单独改变解码精度未消除上游偏差。

修复后三组的文本、条件、噪声、首步 28 个块、预测和全部 12 步 latent 均字节一致。VAE 与 RGB 仍有可量化的差异，Euler A 的 VAE 相对 RMSE 最高，RGB 平均绝对差为 1.908。完整数据见[逐节点表](benchmark/sage-free-nodes.csv)，其中 `mismatches` 统计小端 FP32 转储中位模式不同的元素数，RGB 按通道计数。

用 [Forge 参考检查](../tools/check_forge_precision.py) 和 `benchmark_inputs` CPU 辅助程序分别重放时间网格和随机数。三种网格与对应 Forge 捕获逐位一致，初始噪声一致。Euler A 还验证了 `diag/increment1.bin` 至 `increment11.bin` 的 11 次连续增量。该项是独立的随机流复核，完整采样另按上表检查。

## 从第 3 步定位到 K 均值

1. 用 [首块检查](../tools/check_block_inputs.py) 核对 `bf16-block-01` 的 81 份原始双分支张量及 8 份 Sage 输入输出。55 个常规节点与旧的 `artifacts/mp-forge/default` 逐字节一致。用 [DiT 转储检查](../tools/check_dit_trace.py) 验证 `bf16-dit-01` 和 `bf16-dit-02`。二者分别细查第 3 步的 block0 和 block7，每个块另有 81 份张量。两次常规 55 节点与 `bf16-block-01` 相同，每个时刻的 36 份双分支张量共 432 份也相互一致。
2. `bf-sample-2` 的前两步各 34 份可对照转储全部相同。第 3 步 latent、时间、嵌入及 block0 至 block6 仍相同，首处差异为 block7（块号从 0 开始）。该块输出负分支有 2,851 个 BF16 元素不同，正分支全同。至 block27，负分支有 1,696,791 个元素不同，最终负预测差 43,293 个，正预测仍全同。
3. `bf-sample-3` 用 `ANIMA_SAGE_INSPECT=3:7` 细查该块。对照 40 个内部节点，24 个全同，16 个仅负分支不同。自注意力输入、投影和归一化旋转后的 Q/K/V 一致，`self_attn.output_proj.in` 差 35 个 BF16 元素，输出投影后差 630 个，门控残差后差 151 个。详见[分支差异](benchmark/sage-free-block7.csv)，其中 `_hnd` 已按实际头和序列布局换序比较。
4. 用该块的原始 Q/K/V 单独重放。自注意力 K 均值仅 1/4096 不同，平铺索引 649 对应负分支、头 5、通道 9，均从 0 编号。旧值 `0xbcaf`，参考 `0xbcb0`。中心化 K 有 681/4,194,304 个差异，K INT8 有 2 个，注意力输出有 35 个。Q、K、V 的缩放值、Q INT8、V FP8 全同。交叉注意力在相同参考输入下 9 项全同。这里统计的是位模式不同的元素数。

### 修复和复核

旧核将 16 个 warp 的部分和依次相加。提交 `ebf553a` 针对 1024 键增加 `mean_k_1024`，用一个 512 线程块处理 32 个通道，在共享内存里复现观测到的 Torch 归约顺序。按 16 个逻辑线程块、每块四个逻辑 warp 分组，以 `(0+2)+(1+3)` 合并 warp，之后再合并分组。通用核也调整末级四路归约。计算保持 FP32，末尾乘倒数再舍入 BF16。

从实测 K 原始位按两个顺序在 CPU 重算，头 5 通道 9 的 FP32 均值从 `0xbcaf7ffe` 变为 `0xbcaf8000`。后者恰在 BF16 中点，按最近偶数舍入为 `0xbcb0`。两种顺序与参考的差异数分别为 1 和 0。修复后实卡固定输入的自注意力和交叉注意力各 9 项全同。

初次 `bf-sage-tap-01` 的清单顶层 `source_path` 和源摘要指向 block7，嵌套 `traces.*.path` 沿用 block0 的标签。已从 block7 独立复核 Q/K/V 和输出，逐文件核对两种长度各 13 份张量。重新采集的 `bf-sage-tap-02` 标签正确，全部 26 份张量与首次重放相同。两次原始采集及失败日志均保留。

修复后的 `bf-sample-4/trace/diag/dit` 与 `bf16-dit-02/diag/dit` 每步 **34/34** 份文件 SHA256 相同，共 **408/408** 份，含全部 336 个双分支块输出和 12 份双分支预测。Rust 没有在每步另存 `context` 和解包前的 `final_layer`，不把这 24 份 Forge 文件计入直接对照。Euler 和 Euler A 只做了 55 节点回归。

[每步哈希表](benchmark/sage-free-dit.csv)按 `latent`、`t`、`x_embedder`、`global`、`t_embedding_norm`、`block0` 至 `block27`、`pred` 排列。Rust 的 `t_embedder.1.linear_2` 对应 Forge 的 `global`。每步摘要为依次拼接 34 个文件的二进制 SHA256 摘要后再次做 SHA256。`latent_exact` 指 DiT 输入，采样更新后的 FP32 latent 另见逐节点表。

## 独立算子和固定输入

- `chain-1.log` 从首块输入连续执行合并 QKV、RMSNorm、RoPE、Sage 和输出投影。17 项中 Q、K、中心化 K 分别差 2、10、6 个元素，最终投影一致。角度表改用 CUDA `image_angles`，保留 44/42/42 频率舍入。后续 `chain-2.log` 至 `chain-4.log` 均 17/17 一致。
- `bf-block-1.log`、`bf-block-2.log` 分别从固定嵌入执行首块和连续 28 块，59/59 和 86/86 一致。`bf-block-3.log` 从首步 latent、时间和条件开始，验证到正负预测，97/97 一致。计数按日志检查行统计，包含不同注意力阶段的同名输出。见[各次日志摘要](benchmark/sage-free-probes.csv)，路径相对 `artifacts/mp`。
- `bf-vae-1` 只从 Forge 的 `step12.bin` 解码，VAE 和 RGB 两项均通过。其 `vae.bin`、`rgb.bin` 与 `bf-sample-4` 自由采样结果分别逐字节一致。PNG 嵌入的运行信息不同。该固定输入测试与自由采样分开记录。

## 复核命令

本次 Forge 参考使用以下参数。重采时使用新目录，已有五份参考可直接用于后面的复核。固定块重放命令使用后续补充的 `replay_sage_block.py`，其中独立首块采集只提供 Sage 环境和内核参数。

```powershell
$py = 'G:/sd-webui-forge-neo-aki-v1/python/python.exe'
$forge = 'G:/sd-webui-forge-neo-aki-v1/sd-webui-forge-classic'
$fresh = (New-Item -ItemType Directory -Path "artifacts/mp/large/forge-$((New-Guid).Guid)").FullName
$captureArgs = @('-I','-B','tools/forge_precision.py','--forge',$forge,'--profile','default')
& $py @captureArgs --sage --block-inputs --out "$fresh/bf16-block-01"
& $py @captureArgs --trace-dit --inspect-dit 3:0 --out "$fresh/bf16-dit-01"
& $py @captureArgs --trace-dit --inspect-dit 3:7 --out "$fresh/bf16-dit-02"
& $py @captureArgs --solver euler --out "$fresh/bf16-euler-01"
& $py @captureArgs --solver euler-a --out "$fresh/bf16-euler-a-01"
& $py -I -B tools/replay_sage_block.py artifacts/mp-forge/sage-sm89-01 "$fresh/bf16-dit-02/diag/dit/step3/block7" --out "$fresh/bf-sage-tap-02"
```

在历史提交 `ebf553a` 对应的构建中使用以下探针参数。参考从隔离的 Forge 进程取得。以下命令复用已保留的参考，新的结果写入独立目录。测试用的旧程序 `artifacts/mp/bf-4.exe` SHA256 为 `076ad3f236294bebd34d7e5edd3f9a06d26da63d60bc55647d067ce0595e630b`。

```powershell
$py = 'G:/sd-webui-forge-neo-aki-v1/python/python.exe'
$root = 'artifacts/mp/large'
$exe = 'artifacts/mp/bf-4.exe'
$ref = "$root/bf16-block-01"
$out = (New-Item -ItemType Directory -Path "$root/recheck-$((New-Guid).Guid)").FullName
& $py -I -B tools/check_block_inputs.py $ref --require-sage --baseline artifacts/mp-forge/default
& $py -I -B tools/check_dit_trace.py "$root/bf16-dit-01" --baseline $ref
& $py -I -B tools/check_dit_trace.py "$root/bf16-dit-02" --baseline "$root/bf16-dit-01"
& $exe artifacts/mp-forge/sage-sm89-01 --chain
& $exe $ref --block
& $exe $ref --stack
& $exe $ref --prediction
& $exe "$root/bf-sage-tap-02/2x1024x1024"
& $exe "$root/bf-sage-tap-02/2x1024x512"
& $exe $ref --vae "$out/vae"
& $py -I -B tools/compare.py $ref "$out/vae" --stages vae rgb --png "$out/vae/result.png" --limits tools/fp16-flow.json
```

完整采样时只为 DPM++ 2M 启用每步诊断。第 3 步 block7 定位实验的附加开关为 `ANIMA_SAGE_TRACE=1` 和 `ANIMA_SAGE_INSPECT=3:7`。复测时在独立 PowerShell 会话执行。

```powershell
Remove-Item Env:ANIMA_SAGE_INSPECT -ErrorAction SilentlyContinue
foreach ($name in 'bf16-block-01','bf16-euler-01','bf16-euler-a-01') {
    $env:ANIMA_SAGE_TRACE = if ($name -eq 'bf16-block-01') { '1' } else { '0' }
    $capture = "$root/$name"
    $result = "$out/$name"
    & $exe "$capture/manifest.json" --sample $result
    if ($LASTEXITCODE -ne 0) { throw "Sample failed for $name" }
    & $py -I -B tools/compare.py $capture "$result/trace" --png "$result/result.png" --limits tools/fp16-flow.json --report "$result/check.json" --csv "$result/check.csv"
    if ($LASTEXITCODE -ne 0) { throw "Comparison failed for $name" }
}
Remove-Item Env:ANIMA_SAGE_TRACE
```

## A64 标准版大尺寸自由采样

在 A62 开发包之后，显式 `--attention sage` 新增四种尺寸。标准版、12 步 DPM++ 2M / Normal、seed 1234、CPU RNG、合批 CFG 4、shift 1、无 LoRA。高显存 SM89，文本按源权重升至 FP32，BF16 DiT 和 VAE，原生 SageAttention2。各尺寸在 Forge 独立运行并用 Torch Dispatch 检查首尾两个时间步的全部 28 层，每组 112 个 INT8 QK / FP8 V 调用。每个参考也保存首步第一块的原始双分支数据。CLI 只用请求参数和种子生成，不读取中间参考张量。

| 宽×高 | 真实 / 补齐查询行 | 达标 | 逐字节一致 | VAE 相对 RMSE | RGB 最大差 | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 768×768 | 2304 / 2304 | 55 | 53 | 0.003969 | 29 | 55.024 | 0.998802 |
| 1024×1024 | 4096 / 4096 | 55 | 55 | 0 | 0 | ∞ | 1 |
| 832×1216 | 3952 / 3968 | 55 | 53 | 0.002919 | 14 | 57.698 | 0.999302 |
| 1216×832 | 3952 / 3968 | 55 | 53 | 0.003887 | 30 | 55.444 | 0.999343 |

每条轨迹的词元、文本、条件、初始噪声、RoPE、注意力、28 层、双分支预测和 12 步 latent 全等。其余六项都在 VAE 与 RGB。实卡缓存测试另用两步请求在同一引擎切换 512²、竖图、横图、竖图、768²、1024²、512²，中途拒绝相同面积的非法尺寸，并用新引擎复验横图。转置丢弃补齐行及零值 V 测试通过。

原始输入和输出位于 `artifacts/mp/large/bf16-{宽}x{高}-01` 与 `sage-matrix-large-a64`。数据表 SHA256 为 `904baab859b894dd2a0654168cde0841aab90d973203bb50f564de220c4cb7d5`，程序为 `anima-cli-a64.exe`。本轮有诊断开销，不能作为整图计时。此处只覆盖标准版单一采样配置。复现时为每次测试指定新目录。

```powershell
& $py -I -B tools/forge_precision.py --forge $forge --out $ref --profile default --solver dpmpp-2m --steps 12 --seed 1234 --shift 1 --width 768 --height 768 --dispatch --sage --block-inputs
& $py -I -B tools/sage_matrix.py --large --dit-blocks 28 --attention sage --benchmark-config $config --exe $cli --inputs $inputs --references $ref --out $fresh
```

## A68 大尺寸 Auto 核对

同一组四份 Forge 原始参考、未改的 `tools/fp16-flow.json`、真实双分支、独立 CPU 随机源与种子 1234，DPM++ 2M Normal，12 步，CFG 4，shift 1，标准 28 层无 LoRA。A68r 两个方形各 55/55 全等，矩形各 53/55。A68s 四组各 55/55，含 48 个 latent 与全部 VAE、RGB。两组原始记录在 `artifacts/mp/nvme/sage-matrix-large-a68r`、`sage-matrix-large-a68s`。A68s 双端程序 SHA256 为 `2735619dafbf2f9ad53418dd3163217b8f9f63bb3d2105da0ca2ddee998f24b8`，后者 metrics.csv 为 `7fedfe6d1eb8c2be076f9c339651f194324d60d4944457524547a603cdefce56`。独立解码过程见[逐层记录](sage-vae.md)。

```powershell
& $py -I -B tools/sage_matrix.py --large-auto --attention auto --dit-blocks 28 --benchmark-config $config --exe $cli --inputs $inputs --references $ref --out $fresh
```

`--large-auto` 要求运行时实际启用 SM89 BF16、INT8 QK、FP8 V 和正确的高宽。回退将使检查失败。原 `--large --attention sage` 和 512² 验证独立保留。大图 Auto 选择在引擎初始化时读取一次可用显存，12 GiB 是本轮保守的自动选择门槛，同机标准 1024² CUDA-only 的连续进程整卡峰值为 9055 MiB。尚未验证 12 GiB 物理显卡，不保证并发进程下显存充足。

[三轮逐图汇总](benchmark/sage-large-a68.csv)保留 12 条轨迹的初始参考摘要、CLI 摘要与指标摘要。各尺寸在三轮使用相同的 Forge 清单。另用 `sage_large_auto` 在实卡上验证新建引擎、同提示与尺寸下的采样器回退、离线 LoRA 触发的尺寸回退和卸载恢复。

## A71 大图 V 的向量化

- 用 `vector_values_match_scalar_bits` 在 SM89 实卡比较 B=1、2 和 N=512、1024、2304、3952、4096 的完整 E4M3 缓冲与 FP32 缩放位。对照始终是保留的逐通道标量实现。另用 `zero_value_channels_are_finite` 覆盖全零与非对齐尾部。两项通过，见 `artifacts/mp/zero-vector-v-a71.log`。
- 对 `large/sage-large-a63/ref` 的 6 个独立固定输入重跑 `tools/sage_large_shapes.py check`，54/54 项全等。再将 `check_sage` 用于实际四种大图的 `diag/sage`，8 组自注意力与交叉注意力共 435,748,864 个元素同字节。报告为 `sage-large-a71.log` 和 `raw-sm89-a71-宽x高-01-native.log`。
- 四组 Auto 自由生成相对于各自 Forge 参考均 55/55 全等，含 48 步 latent。另核对 `nvme/sage-matrix-large-a71` 与 `nvme/sage-matrix-large-a68s` 的 220 份原生张量、4 张 PNG 和 1 份指标 CSV，共 3,680,872,747 字节一致。[设备计时](performance-optimization.md)独立执行。
