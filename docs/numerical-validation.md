# 数值验证

验证分为独立的算子测试、固定初始噪声下的逐层对照、最终 PNG 对照。所有阈值按同一份权重、同一采样参数比较。切换权重或精度时重新建立对应的参考。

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
    'generate', '--backend', 'cuda', '--model', $params.model,
    '--text-encoder', $params.text_encoder, '--vae', $params.vae,
    '--prompt', $params.prompt, '--negative', $params.negative,
    '--width', '512', '--height', '512', '--steps', '12', '--cfg', '4',
    '--shift', '1', '--seed', '1234', '--noise', "$ref/noise.bin",
    '--dump', $run, '--output', "$run.png"
)
& ./target/release/anima-cli.exe @flags
& $py -B tools/compare.py $ref $run --png "$run.png" --limits tools/fp16-flow.json --report "$run.json" --csv "$run.csv"
```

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

对照 Forge 的 `modules_forge/packages/k_diffusion/sampling.py` 分别导出 6 步标量轨迹，覆盖 Euler/Uniform、Euler A/Simple、DPM++ 2M/Normal、DPM++ SDE/Karras。采用解析速度场和显式提供的噪声增量，容差为 2e-5。DPM++ SDE 半步与整步共用第一段布朗增量，并按时间间隔组合第二段。未复刻 torchsde 的布朗树随机数索引，同一种子的 SDE 图像不能保证逐像素重现。标量轨迹只验证积分器，完整模型的逐层比较使用下列样例。

## 固定图像样例

GPU 为 RTX 4080 SUPER，驱动 621.14，参考使用 PyTorch 2.10.0+cu130。Qwen3 0.6B 与 `qwen_image_vae.safetensors` 共用。正向为蓝天下湖边小红屋，完整提示词见 [reference.py](../tools/reference.py)。初始噪声 SHA256 为 `4a8b1e7cea5fa59a91a355769e7901895e36da59d8735f45a935106c4eaebdd7`。LoRA 为 `jinchi_style_anima_v1.safetensors`，权重 0.6，在 28 层和 40 层底模上分别匹配 280 和 400 个线性层。
