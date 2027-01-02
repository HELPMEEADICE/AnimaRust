# 数值验证

[A97](sage-text-memory.md) 在独立 BF16 Sage 参考上通过 23 条自由轨迹、1481 项比较和其中 396 步 latent。固定 latent 的 512² 和 768² 各有 88 个实际节点和 29 个回放节点全等。

[A88](release-a88.md) 在解压后的双端程序上核对 65 条轨迹、3823 个计分节点，另核对三种采样器的 INT8 整网 225 项。后者不进入原有九组摘要。

Uniform 的 Precise 和混合路径分别复现 linspace 与 arange。A84、A85 两轮失败见 [A87 复验](release-a87.md)，阈值、噪声与输入均未改动。

[A86 W8A8](convrot-block.md) 的 16 个固定投影与三条独立整网轨迹分开计数。后者核对 30 次随机抽取、60 个 latent 和最终 RGB，225/225 节点全等。

A81 的 [固定输入与整网结果](sage-stores.md)保留生产 K 和比例的比较，随后独立重算诊断用的居中值。23 条自由轨迹保留逐步 latent、随机数流和最终 RGB 检查。

发行文件复核会扫描每组的所有子目录，清单包含全部 .bin 文件、result.png 与 metrics.csv。任何未列入冻结清单的张量、链接、重解析点或扫描错误都会令该组失败。清单一致不能证明程序身份，仍需对解压程序运行独立数值对照。

## 选择正确的参考

大尺寸 SM89 稠密 BF16 的实验使用 [独立参考和显式 Sage](sage-validation.md)，须核对模型头、首尾两步的 112 次内核调用、CFG 批次、时间网格和 CPU 初始噪声。每条单图轨迹 55 个节点。还可以对 `diag/sage` 运行 `check_sage`，按捕获的自注意力与交叉注意力几何分别检查九个节点。四组显式 FP16 的历史结果继续使用其原始参考。

下方历史流程使用 `--precision precise`。标准和长提示的 `tools/solver_matrix.py --exact-steps --vulkan-precise` 同时检查逐步一致性。Auto 采用[独立的真实 Forge 轨迹](forge-precision.md)和[完整自由采样矩阵](mixed-matrix.md)，另用[固定 latent](vae-benchmark.md)隔离 VAE。二者共用未改动的 `tools/fp16-flow.json`。注意先确认同一 CFG 形态和精度，再比较节点。

验证分为独立的算子测试、固定初始噪声下的逐层对照、最终 PNG 对照。所有阈值按同一份权重、同一采样参数比较。切换权重或精度时重新建立对应的参考。

固定输入的长 Qwen 检查使用 `python -I -B tools/check_text_sdpa.py --gpu --sweep`。完整验证运行 `python -I -B tools/mixed_matrix.py --cases long-fp16-3-dpmpp-2m long-fp16-3-euler-a --devices cuda vulkan --out artifacts/new-long-run`，需先完成独立参考采集和构建。选择未使用的输出目录。两种验证的输入边界和历史失败见[逐层结果](mixed-matrix.md)。

## 回归范围

新构建使用同一份 `tools/fp16-flow.json` 和原有 CLI 校验器。[同权重回归](regression.md)固定噪声，检查 22 组配置，另用 Python 重算全部指标并核对解码像素。[采样器回归](solver-matrix.md)只提供种子，原生生成每一步所需的随机数。CUDA 专项另有[注意力核逐值测试](sdpa.md)。[固定速度场回放](solver-replay.md)单独检查积分器。仅通过速度场回放或图像指标不能替代全轨迹通过。

## 复现固定样例

以下为 Windows PowerShell 命令。只在验证时使用受信任的本机 Forge 源码和它原有的 Python。脚本从指定目录读取并执行网络定义，避免启动 WebUI 或下载资源。`-B` 禁止生成 Python 字节码。所有输出写到工作区的 `artifacts`，运行前为每个候选选择空目录，避免混入旧文件。

```powershell
$root = 'G:\sd-webui-forge-neo-aki-v1'
$forge = Join-Path $root 'sd-webui-forge-classic'
$py = Join-Path $root 'python\python.exe'
$ref = 'artifacts/reference'
$run = 'artifacts/validation-cuda'

& $py -B tools/reference.py --forge $forge --output $ref
$params = (Get-Content "$ref/manifest.json" -Raw | ConvertFrom-Json).args
$flags = @(
    'validate', '--precision', 'precise', '--reference', $ref, '--backend', 'cuda', '--model', $params.model,
    '--text-encoder', $params.text_encoder, '--vae', $params.vae,
    '--prompt', $params.prompt, '--negative', $params.negative,
    '--width', '512', '--height', '512', '--steps', '12', '--cfg', '4',
    '--shift', '1', '--seed', '1234', '--noise', "$ref/noise.bin",
    '--dump', $run, '--output', "$run.png"
)
& ./target/release/anima-cli.exe @flags
& $py -B tools/compare.py $ref $run --png "$run.png" --limits tools/fp16-flow.json --report "$run.json" --csv "$run.csv"
```

原生 `validate --reference` 命令逐层输出 JSON 数据，使用编译时内置阈值进行判断。运行它不需要 Python，只需一份预先生成的基准目录。可选的 `compare.py` 还会验证编码后的 PNG 并导出报告。两者都按 manifest 中的全部节点校验。

换后端时改为 `--backend vulkan`，沿用相同的参考和输入。换底模时给 `reference.py` 指定 `--model PATH`，换 LoRA 时给两端都传相同的 `--lora PATH:0.6`。独立参考支持本机 `lora_unet_` 格式，按实际命中的升降维矩阵和 alpha/rank 计算，并从 Forge 的 `BLOCK_MAPPINGS` 读取 28→40 映射。其他 LoRA 文件的可加载性须单独测试。

默认参考取 CPU 种子 1234。去掉 CLI 的 `--noise` 可同时检验种子重放。`--rng nv` 和 CLI 的 `--nv-rng` 对应 Forge 的 NV 模式。注入初始噪声不能替代祖先采样器后续随机增量的对齐。

## 比较边界

- 测试脚本从 Forge 的 `backend/nn/anima.py`、`backend/nn/llm/llama.py`、`backend/nn/wan_vae.py`、`backend/text_processing/_comfy.py` 等文件装配模型。各文件 SHA256、运行参数、Tensor 维度和峰值分配量记录于 `manifest.json`。这里验证网络计算，未测 WebUI 从启动到出图的整体性能。
- 默认样例使用 Euler，`u = 1 - i / 12`，`sigma = shift * u / (1 + (shift - 1) * u)`，显式设置 shift 为 1。Forge 的 Anima 注册默认 shift 为 3。项目的 Uniform 在连续流时间上均匀取点。Simple、Normal 和 Karras 另按 Forge 的调度定义实现。
- 源权重为 BF16 时，GEMM 用半精度乘数、FP32 累加与残差。PyTorch 侧禁用 TF32 和 FP16 低精度归约，Q/K/V 用 PyTorch SDPA，单帧 VAE 选因果卷积时间轴的最后一片。输出用 ties-to-even 舍入。INT8 对照在 FP32 中按 256 个特征执行规则 Hadamard 旋转，激活与 `weight × scale` 转 FP16 后执行 GEMM。该路径只验证 AnimaRust 的 W8A16 数值约定，尚未对齐 Forge 动态量化激活的 W8A8。
- 二进制文件均为连续小端 FP32。Token ID 也以 FP32 存储，所测词表范围内可无损表示。`qwen_ids`、`t5_ids`、`text`、`cond` 及各自的 `neg_` 版本分别检查分词、最终 RMSNorm、适配器加权后至少 512 个位置的条件。短序列尾部零填充。
- `noise`、`pred`、`neg_pred`、`step1` 到 `step12` 使用 [1,16,1,H/8,W/8]。正负预测都是首步、CFG 前的原始速度。`rope` 为第一层自注意力中归一化并旋转后的 Q，`attn` 在输出投影后采集。`block0` 起的所有层都来自首个正向预测。`vae` 是 HWC 原始浮点输出，`rgb` 是 HWC 三通道整数采样值。传 `--png` 时还检查解码后的 PNG 是否与候选 RGB 转储一致。
- `--stages qwen_ids text cond rope attn block0 pred step1 rgb` 可缩小诊断范围。缺少指定数据、文件截断、形状不符、非有限数值和 ID 差异都会报错。只有全量阶段和阈值同时启用时才能据此判断通过。运行 `python -B tools/test_compare.py` 可检查指标与错误处理。

## 误差和判据

逐层记录最大绝对误差、平均绝对误差、RMSE、相对 RMSE 和余弦相似度。相对 RMSE 等于误差二范数除以参考的二范数。图像 PSNR 取峰值 255。SSIM 按颜色通道计算，11×11 高斯窗，标准差 1.5，按总体矩计算协方差，去掉五像素边界后求平均。

[FP16 流模型的回归阈值](../tools/fp16-flow.json) 以本机 512×512、12 步 Euler 用例为范围。用 `--math-sdpa` 单独改变 PyTorch 注意力归约顺序，保持模型、初始噪声和其余算子相同。标准模型的参考复算在 block12 出现 314.64 的最大绝对偏差，但该层激活 RMS 约 479，相对 RMSE 仅 0.000731。首步正向速度相对 RMSE 0.000122，第 12 步累计到 0.003447。VAE 相对 RMSE 0.02826，RGB PSNR 40.286 dB，SSIM 0.991881。

因此默认比较对 ID 要求完全一致，初始噪声绝对误差限 1e-6，层输出采用相对 RMSE 和余弦双重约束。对速度给 0.002 的相对 RMSE 上限，对累计 latent 给 0.02，对 VAE 给 0.08。最终 RGB 同时要求 PSNR 至少 32 dB 和 SSIM 至少 0.95。这些阈值允许不同 GPU 的归约和舍入误差，属于回归筛查值。其他采样步数、精度和分辨率仍需独立标定。

量化自身误差单独统计。以 2.9B BF16 参考和 2.9B INT8 ConvRot 参考互比，正向首步速度相对 RMSE 为 0.003680，第 12 步为 0.049732，最终 PSNR 为 27.736 dB，SSIM 为 0.896820。量化推理实现的回归对照使用同一份 INT8 权重。

## RNG 与积分器

`cargo test -p anima-sampler` 覆盖 CPU 短向量、16 元素分块、尾部重叠重算、NV 计数器偏移、高位种子、无效输入和取消。另在本机分别用种子 0、1234、68719476913 对每个流连续生成 65536、17、4 个数。相对 PyTorch CPU 的最大绝对误差为 4.7684e-7，相对 Forge `modules/rng_philox.py` 的结果逐个相同。这里的 NV 对照不涵盖随 GPU 网格布局改变的所有 PyTorch CUDA 随机器。

对照 Forge 的 `modules_forge/packages/k_diffusion/sampling.py` 分别导出 6 步标量轨迹，覆盖 Euler/Uniform、Euler A/Simple、DPM++ 2M/Normal、DPM++ SDE/Karras。采用解析速度场和显式提供的噪声增量，容差为 2e-5。DPM++ SDE 半步与整步共用第一段布朗增量，并按时间间隔组合第二段。未复刻 torchsde 的布朗树随机数索引，同一种子的 SDE 图像不能保证逐像素重现。标量轨迹只验证积分器。另可给参考和原生 CLI 同时传入 `--sampler euler-a|dpmpp-2m|dpmpp-sde` 与 `--scheduler simple|normal|karras`，使用原始 Forge 积分公式和双方共享的增量构造规则。完整模型的逐层比较使用下列样例。

## 固定图像样例

GPU 为 RTX 4080 SUPER，驱动 621.14，参考使用 PyTorch 2.10.0+cu130。Qwen3 0.6B 与 `qwen_image_vae.safetensors` 共用。正向为蓝天下湖边小红屋，完整提示词见 [reference.py](../tools/reference.py)。初始噪声 SHA256 为 `4a8b1e7cea5fa59a91a355769e7901895e36da59d8735f45a935106c4eaebdd7`。LoRA 为 `jinchi_style_anima_v1.safetensors`，权重 0.6，在 28 层和 40 层底模上分别匹配 280 和 400 个线性层。

对下表每组执行 Python 与 Rust 两套差分比较。CSV 链接包含每层和每步数据。PSNR 与 SSIM 在 Python 端还交叉检查了完整 PNG。两端均读取同一份初始噪声。首步速度指正向原始预测。表中的 2.9B 为 Anima-2.9B-preview-v1，INT8 为其 ConvRot 量化权重，标准版为 anima-base-v1.0。

| 后端 | 模型 | LoRA | 节点数 | 首步速度 RMSE | 末步 latent RMSE | VAE RMSE | PSNR (dB) | SSIM | 结果 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 标准版 | 无 | 55 | 0.000151 | 0.004551 | 0.031909 | 35.906 | 0.977195 | [通过](validation/cuda.csv) |
| CUDA | 标准版 | 0.6 | 55 | 0.000128 | 0.002390 | 0.014226 | 42.812 | 0.994416 | [通过](validation/cuda_lora.csv) |
| CUDA | 2.9B | 无 | 67 | 0.000124 | 0.005416 | 0.031503 | 36.040 | 0.979908 | [通过](validation/cuda29.csv) |
| CUDA | 2.9B | 0.6 | 67 | 0.000121 | 0.002618 | 0.013342 | 43.369 | 0.994934 | [通过](validation/cuda29_lora.csv) |
| CUDA | INT8 | 无 | 67 | 0.000110 | 0.005953 | 0.031086 | 36.152 | 0.985498 | [通过](validation/cuda8.csv) |
| CUDA | INT8 | 0.6 | 67 | 0.000110 | 0.003617 | 0.020568 | 39.704 | 0.989367 | [通过](validation/cuda8_lora.csv) |
| Vulkan | 标准版 | 无 | 55 | 0.000172 | 0.002330 | 0.020334 | 39.776 | 0.991528 | [通过](validation/vk.csv) |
| Vulkan | 标准版 | 0.6 | 55 | 0.000174 | 0.005601 | 0.025388 | 37.877 | 0.985229 | [通过](validation/vk_lora.csv) |
| Vulkan | 2.9B | 无 | 67 | 0.000149 | 0.003193 | 0.018204 | 40.739 | 0.993001 | [通过](validation/vk29.csv) |
| Vulkan | 2.9B | 0.6 | 67 | 0.000150 | 0.003339 | 0.017404 | 41.133 | 0.992791 | [通过](validation/vk29_lora.csv) |
| Vulkan | INT8 | 无 | 67 | 0.000131 | 0.007684 | 0.036135 | 34.857 | 0.977723 | [通过](validation/vk8.csv) |
| Vulkan | INT8 | 0.6 | 67 | 0.000141 | 0.002739 | 0.016353 | 41.660 | 0.993156 | [通过](validation/vk8_lora.csv) |

上述 756 个节点上两套指标的最大绝对差为 1.14×10⁻¹² 以内。记录对应的测试程序 SHA256 如下。后续优化版需独立复验。

- CUDA 初次端到端构建 `12eb897132d02056380d052f95377fa000b2abaf5430d94bf4fa8784a27f2a03`
- Vulkan 单后端构建 `c56a677041ea3c01e274a5e9e207e60782166451022a3e1e63a17fc24f0694b5`

验收期间存在并发任务和磁盘转储。上表只比较数值，性能测试应关闭转储并独占 GPU。

## 其他分辨率与采样器的诊断

CUDA 标准版还做了 [384×256 的 Euler A / Simple 测试](validation/diagnostic-euler-a.csv)，8 步、shift 3、CFG 4、CPU 随机源、seed 1234。两端独立生成噪声，包括每一步的随机增量。参考与 CLI 都可通过附加 `--sampler euler-a --scheduler simple --steps 8 --width 384 --height 256 --shift 3` 并去掉 `--noise` 来复现，需替换原有的步数和尺寸选项。

此组未通过上述 512×512 Euler 的阈值。初始噪声最大绝对误差 2.38e-7，首步正向速度相对 RMSE 0.000132，末步 latent 相对 RMSE 0.010135。VAE 相对 RMSE 0.092452 超过 0.08，RGB 为 31.478 dB 和 0.945681，分别低于 32 dB、0.95。后续已重放同一份 VAE 输入并补完 DPM++ 2M 和 SDE 的完整模型对照，见[采样与解码误差分析](samplers.md)。

## 压缩权重和社区微调的重放方法

以下命令复用上文的 `$py`、`$forge` 和仓库根目录。使用 `docs/weights.md` 指定版本，下载文件不参与分发。独立参考在读入 GGUF 后通过 Python gguf 0.19.0 解码，对整合式文件使用其内置 Qwen3、适配器和 VAE。FP8 E4M3FN 参考由 PyTorch 将字节按类型转换为 FP32 并乘各矩阵的 F32 缩放。输出按原有 ReferenceLinear 规则舍入，测量同权重执行误差。使用与 BF16 原模型的差异评估量化损失时需要另设实验。

```powershell
$m = Join-Path $forge 'models'
$style = Join-Path $m 'Lora/Style/jinchi_style_anima_v1.safetensors'
$q = 'artifacts/quant'
$extra = @{
    'fp8' = @('--model', "$q/anima-base-v1.0-fp8.safetensors")
    'fp8_lora' = @('--model', "$q/anima-base-v1.0-fp8.safetensors", '--lora', "${style}:0.6")
    'gguf' = @('--model', "$q/anima-base-v1.0-Q4_K_S.gguf")
    'aio_lora' = @('--model', "$q/Anima-V1-Turbo-AIO-Q4_K.gguf", '--lora', "${style}:0.35",
        '--cfg', '1', '--steps', '8', '--negative', 'low quality', '--prompt',
        'masterpiece, best quality, scenery, red lighthouse on a rocky coast, ocean, clouds, sunset, waves, rocks, sea')
    'silver' = @('--model', "$m/Stable-diffusion/silvermoonmixAnimaEvolved_v2329B_bf16.safetensors")
}
foreach ($id in $extra.Keys) {
    $flags = $extra[$id]
    & $py -B tools/reference.py --forge $forge @flags --output "artifacts/reference$id"
    if ($LASTEXITCODE) { throw "Cannot generate reference $id" }
}
./tools/matrix.ps1 -Cases fp8,fp8_lora,gguf,aio_lora,silver -Out artifacts/new-matrix
./tools/test-hardware.ps1 -Models $m -Gguf "$q/anima-base-v1.0-Q4_K_S.gguf" `
    -Fp8 "$q/anima-base-v1.0-fp8.safetensors" -Lora $style `
    -Lora2 "$m/Lora/Style/BlueArchiveStyleB1.safetensors"
```

执行验证时读取 manifest 指定的真实文件路径。若融合 checkpoint 内置文本和 VAE，两项路径与主文件相同，原生验证不会重新指定外部组件。脚本支持按 manifest 重放多份 LoRA，强度为零也保留。始终从可信的本地目录读取对照清单。
## CPU 正态随机数的零符号

本机 ATen AVX2 路径在 Box–Muller 乘积后还执行标准差 1、均值正零的乘加。省略这一步会产生数值相等但符号位不同的零。种子 1235、从 0 开始的第 6095004 个值复现该问题。修正后用五种尺寸、种子 1234 至 1247、每种 28 次连续抽样独立检查 384548864 个 FP32 值，全部与 Torch CPU 逐字节相同。单测 `torch_avx2_zero_radius` 另用种子 102011 核对两个正零和完整 2048 个值的位哈希。
## SM89 默认 Forge 的独立 CLI 回归

`73cede7` 的双端嵌入 PTX 版本 `artifacts/mp/v35.exe` 在 CUDA 下用 `generate --precision auto --attention sage --memory high` 实际出图。参考来自 `artifacts/mp/large/bf16-{block,euler,euler-a}-01`，相应输出位于 `artifacts/mp/large/sage-a35/`。每次仅交给引擎模型、提示、种子与参数。未注入参考噪声、时间步或中间值。相同限值检查 165 项全过，159 项逐字节一致。DPM++ 2M、Euler、Euler A 各自的 12 步 latent 全等。只有 VAE 与 RGB 有差异。指标与[独立探针的 4 至 6 号样本](sage-validation.md)相同。

另一次 `sage-bench-01` 全图采集的 16 对 PNG 均通过，含 1234 至 1247 共 14 个种子。最低 PSNR 50.628 dB，最低 SSIM 0.998247。详见 [RGB 对比表](benchmark/sage-images-a35.csv)。这是多种子 RGB 测试，不能替代逐层检查。原始对照记录保存在 `artifacts/mp/large/sage-images-01`。

构造的全零 V 在 `zero-a35.log` 复现 BF16 NaN（0x7fff）。`8b011ea` 在输出缩放为零时将量化乘数清零，`zero-a36.log` 对 512、687、1024 行均通过。`sage-check-06` 复核 62 个形状、558 个结果，继续逐字节一致。
## 默认 Auto 的 BF16 验收范围

在 SM89 的标准版 512²、CFG 4、shift 1、CPU 随机源上，以 `tools/sage_matrix.py --attention auto` 对 A47 做九组自由采样。每个独立进程按模型、文本编码器、VAE 和请求决定实际路由。检查程序强制核验本机 Forge 默认配置、SM89、原始模型与源文件哈希、种子流、时间步和 Rust 实际 Sage 计划。每个模型的初始噪声和采样随机数均独立生成。原始数据位于 `artifacts/mp/large/sage-matrix-a47`，见[全部 567 行指标](benchmark/sage-auto-a47.csv)。

| 求解器 | 12 步种子 | 20 步种子 | 28 步种子 | 各轮逐字节相同 |
|---|---:|---:|---:|---|
| DPM++ 2M | 1234 | 6200 | 6280 | 55/55、63/63、71/71 |
| Euler | 1234 | 6201 | 6281 | 55/55、63/63、71/71 |
| Euler A | 1234 | 6202 | 6282 | 55/55、63/63、71/71 |

相同的范围包括所有 180 步 latent 和最终解码。独立 [BF16 VAE 对照](sage-vae.md) 和 [16 对 PNG](benchmark/sage-images-a46.csv) 不计入这些节点。`tools/fp16-flow.json` 的 SHA256 仍为 `cfad80791d24b260402db8b6abe5428d023c73b5aa5563dd8d1771cac3f329ee`。自动切换测试另做 17 次出图，交替改变长短边、CFG、长正负条件、LoRA，分别与显式 Sage、FP16 比较。上表没有覆盖其他 GPU、分辨率及权重。
## 区分 28 层和 40 层的原生 BF16 参考

`tools/sage_matrix.py` 从实际 safetensors 目录检查 BF16 存储、无缝数据区间、每层 20 个矩阵或向量及其尺寸、7 个共享权重和组件参数数目。28 层与 40 层的 DiT 分别有 1,956,405,248 与 2,786,883,584 个参数。40 层模型中另存的三个位置缓冲合计 299 个元素，不计入 Forge 参数。文本适配器计入文本分支。没有连续覆盖所有块、缺失任一采样步或多出根节点均报错。

单次矩阵用 `--dit-blocks 28` 或 `--dit-blocks 40` 锁定深度，省略时以第一份通过核查的权重为准。每组应有 15 + 深度 + 步数个根节点，12 步分别为 55 和 67 项。旧 28 层程序可不含深度字段，40 层必须记录 `precision.dit_blocks=40`。CPU 选项 `--verify-only` 仅核查参考与模型，不能证明实卡采样通过。已重验 9 份标准参考，见 `artifacts/mp/large/sage-matrix-a51-verify28`。
## A55 大分辨率显式 FP16

标准版、高显存、合批 CFG 4、Shift 1、CPU 种子 1234、12 步 DPM++ 2M / Normal。用 `tools/forge_precision.py --profile fp16` 为每个尺寸独立采集，再用 `tools/mixed_matrix.py` 驱动 v55 的 CUDA 和 Vulkan。只传种子，未注入初始噪声或中间值。阈值仍为 `tools/fp16-flow.json`。原始参考在 `artifacts/mp/large/highres-forge`，完整 trace 和报告在 `artifacts/mp/large/highres-a55`。

[四个尺寸的逐组结果](benchmark/fp16-resolutions-a55.csv)覆盖 768×768、1024×1024、832×1216 和 1216×832。八组共 440/440 项达标，424 项逐字节一致，包含 96/96 步 latent。各组最早的非零误差均出现在 VAE，只有 VAE、RGB 两个节点存在差别。RGB PSNR 62.265–64.989 dB，SSIM 最低 0.999831。逐层导出及磁盘写入影响运行耗时，不能用这些耗时做热推理比较。此组无 BF16 Sage 证据。
## A56–A57 动态合并回归

四组 BF16 的独立合并与自由采样数据见[Forge 精度记录](forge-precision.md)。动态切换测试使用真实 CUDA 引擎和两份 LoRA，先后加载 A、A+B、第二项无效的组合、再回到 A，检查失败后仍能生成 B 组合原图。随后令 CFG=1 进入 FP16，用独立 FP16 引擎核对像素，再恢复 Sage 和卸载。显式 Sage 引擎先合并双项再合并单项，并在拒绝在线增量后复查图像。两份 LoRA 合并前后目标并集都为 280，具有相同矩阵数的切换也必须失效缓存。A/B/A 和卸载后复核设备常驻字节。实测 `sage_auto` 通过，日志 `artifacts/mp/test-sage-merge-a57.log`。
### 离线 LoRA 参考核验

[四组 A56 明细](benchmark/sage-lora-a56.csv)记录了首块全部投影、整图轨迹、合并时间和各参考的摘要。采集时使用 `--dispatch --block-inputs`。用 `tools/sage_matrix.py --attention auto --dit-blocks 28 --references <单项目录> <双项目录> --out <新目录>` 复验。2.9B 使用另一输出路径和 `--dit-blocks 40`，传入对应的 40 层参考。

验证器对完整十类投影的适配器逐文件核对原始因子、层数、映射、哈希、顺序、强度与目标并集。检查 Dispatch 中 28 层单、双项分别 280 和 560 次 FP32 mm，40 层为 400 和 800 次，并核对最终 BF16 首块探针、每层权重类型与 CLI 的实际合并矩阵数。原有非 LoRA 参考仍独立验收。部分投影的适配器可由引擎加载，但不纳入这个完整投影测试集。
A57 用上述增强检查重新生成四组，`artifacts/mp/large/sage-matrix-a57-lora-{28,40}` 的 244 个节点全部逐字节相同。

A68s 通过[四组大图 Auto 全节点核对](sage-validation.md)，四个尺寸均为 55/55 全等。独立解码检查保留 88 个实际节点和 29 个归一化回放。对于矩形，额外核对 9 个文件的 18 行 BF16 重叠内容。未通过的 A64、A66、A68p 与 A68r 分条实验见 [Wan 验证记录](sage-vae.md)。

## A69 发行包的额外检查

[解压包实测](release-a69.md)按每组的独立精度参考完成自由采样后，使用 `python -I -B tools/release_matrix.py artifacts/mp/nvme --build 69` 复核此前可重复的文件。目录名中的构建号可以替换。工具校验九组完整清单、轨迹数、节点数、逐步 latent 和原阈值摘要。名称、数值符号位或未计分张量的任何变化都会触发失败。已有报告不重写。Forge 原始参考和数值比较器仍须独立运行。
