# ComfyUI 原生节点实测

ComfyUI 0.45.0 在本机 RTX 4080 SUPER 上连续生成 512×512 的湖景图。复用正负文本条件后，Euler a / Simple 平均每张 **0.9221 秒**，DPM++ 2M / Normal 平均 **0.9293 秒**。每组包含一张首次生成和两张热运行样本，样本数不足以判定采样器的速度排序。

## 测量条件

- Windows x86_64，驱动 621.14，ComfyUI 自带的 Python 3.13.11、PyTorch 2.9.1+cu130。每组单独启动进程，按顺序运行，测量窗口中没有其他项目 GPU 作业。操作系统可能缓存权重文件。
- 读取 [Forge 基准](forge-solvers.md) 使用的同一份 `anima-base-v1.0.safetensors`、`qwen_3_06b_base.safetensors` 和 `qwen_image_vae.safetensors`。图像批量 1，12 步，CFG 4，shift 1，种子依次为 1234、1235、1236。使用同一组湖畔红色木屋正负提示词，不使用 LoRA 或外部噪声。
- [测试程序](../tools/comfy_bench.py) 直接运行 ComfyUI 的 `UNETLoader`、`CLIPLoader`、`VAELoader`、`ModelSamplingAuraFlow`、`CLIPTextEncode`、`EmptySD3LatentImage`、`KSampler`、`VAEDecode` 和 `SaveImage`。直接调用节点的时间不包含网页、工作流排队、图调度、网络传输或预览。种子变化时，脚本显式复用前一张的原始文本编码和空 latent。条件适配仍在每次采样的准备阶段执行。
- 本机 `comfy/supported_models.py` 给 Anima 设置的 shift 默认为 3。调用内置 `ModelSamplingAuraFlow.patch_aura(shift=1.0)` 保留 flow 类型和 multiplier 1。两种调度器均使用原生网格。观测钩子只记录输入并转发原参数，逐张检查实际采样函数、13 个 FP32 sigma，以及进入 DiT 的两路条件各 12 个时间步。六张的网格与 Forge 同种子的合并 CFG 记录逐值相同。每步一次 CUDA 前向、两路合并。
- 启用 FP16 组件参数选项和 PyTorch 注意力，禁用 TF32、FP16 矩阵乘低精度归约、动态显存管理和 cudaMallocAsync。使用常规 PyTorch 显存分配器。原始记录保留全部启动选项、组件参数统计、种子、时间步、CFG 批次和 RGB 哈希。

## 计时和内存

[首组原始记录](benchmark/comfy-euler-a.json) 命中 `sample_euler_ancestral_RF`。[第二组原始记录](benchmark/comfy-dpmpp-2m.json) 命中 `sample_dpmpp_2m`。条件、去噪、VAE 时间由 CUDA 事件测得，包含阶段边界之间的主机等待。条件阶段包括空 latent，去噪阶段包含噪声生成、条件适配和采样。首张各阶段还可能包括按需加载。整图为条件阶段开始至完整解码后 CUDA 同步结束的墙钟时间。仅首图调用原生保存节点，写盘时间单列。

| 算法 | 种子 | 条件 s | 去噪 s | VAE s | 整图 s | PNG s |
|---|---:|---:|---:|---:|---:|---:|
| Euler a / Simple | 1234 | 0.2973 | 2.1907 | 0.2067 | 2.6950 | 0.0485 |
| Euler a / Simple | 1235 | <0.0001 | 0.8904 | 0.0331 | 0.9236 | — |
| Euler a / Simple | 1236 | <0.0001 | 0.8876 | 0.0329 | 0.9206 | — |
| DPM++ 2M / Normal | 1234 | 0.3111 | 2.1475 | 0.1853 | 2.6441 | 0.0377 |
| DPM++ 2M / Normal | 1235 | <0.0001 | 0.8988 | 0.0331 | 0.9320 | — |
| DPM++ 2M / Normal | 1236 | <0.0001 | 0.8931 | 0.0334 | 0.9266 | — |

热运行吞吐量按 24 步除以两次去噪总秒数，分别为 **13.50** 和 **13.39 步/秒**。两个工作进程均从进入测试函数计算初始化，直到加载模型前同步完成。载入包括三个加载节点、shift 设定和 CUDA 同步。进程总时长包含 Python 启停、三次生成、首图保存和验证，排除准备与清理临时目录。显存为 PyTorch 分配器峰值，工作集为 Windows 工作进程峰值，均按 2²⁰ 字节换算 MiB。

| 算法 | 初始化 s | 载入 s | 进程总时长 s | 分配峰值 MiB | 保留峰值 MiB | 工作集峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| Euler a / Simple | 4.9143 | 1.6412 | 12.0888 | 5732.73 | 5894 | 8825.96 |
| DPM++ 2M / Normal | 4.8007 | 1.6862 | 11.9892 | 5732.73 | 5894 | 8825.95 |

## 为什么同一 seed 的结果会不同

实测 DiT 连同文本适配器共 2,091,068,928 个 FP16 参数，实际 DiT 输入为 CUDA FP16。ComfyUI 的 `comfy/ldm/cosmos/predict2.py` 在 FP16 模式下将块内残差流升为 FP32，在注意力、MLP 和最终投影前转换回计算精度。VAE 有 126,892,531 个 FP16 参数。即使启用 `--fp16-text-enc`，文本模型仍有 596,049,920 个 BF16 参数和一个 FP32 元素。本机 `comfy/text_encoders/anima.py` 优先采用从原权重检测出的 Qwen 数据类型。与 Forge、AnimaRust 的实际舍入路径有差异。

ComfyUI 的 `comfy/sample.py` 在 CPU 上按 seed 生成初始噪声。Euler a 随后通过 `comfy/k_diffusion/sampling.py` 的 `default_noise_sampler` 在 latent 所在设备上用相同 seed 新建生成器，本次为 CUDA。Forge 的 `TorchHijack.randn_like` 和 AnimaRust 的 CPU 随机源则继续使用前一条 CPU 流。DPM++ 2M 不再抽取祖先噪声。因而仅对齐种子和 sigma 仍不足以使两种 Euler a 的随机输入相同。数值验收中需重放逐步噪声，参见[积分器回放](solver-replay.md)。

下表对比种子 1234 的首图，采用 [compare.py](../tools/compare.py) 的 8 位 RGB 指标和 11×11 高斯窗口 SSIM。ComfyUI 的 Euler a 首图与另一次隔离短测逐像素相同。跨实现差值包含随机源、框架及精度差异，不能作为单个算子的误差界。

| 算法 | 对照对象 | 最大绝对误差 | MAE | RMSE | 余弦相似度 | PSNR dB | SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| Euler a / Simple | Forge Neo | 243 | 44.0343 | 63.7623 | 0.901947 | 12.0395 | 0.293719 |
| Euler a / Simple | AnimaRust CUDA | 246 | 43.9717 | 63.7156 | 0.902351 | 12.0459 | 0.294508 |
| DPM++ 2M / Normal | Forge Neo | 227 | 3.8821 | 8.0398 | 0.998515 | 30.0259 | 0.959520 |
| DPM++ 2M / Normal | AnimaRust CUDA | 186 | 3.6310 | 7.4447 | 0.998731 | 30.6939 | 0.964064 |

## 复现

在项目根目录执行。脚本使用本机受信任安装的临时源码副本，独立输入、输出、用户、临时和缓存目录，禁用自定义节点和联网，原模型只读。工作进程通过 Python 审计钩子拦截常见写入和外网连接。这些保护仅适用于受信任的本地安装。无需启动服务或读取现有工作流。

```powershell
$root = 'G:\ComfyUI-aki-v3'
$py = Join-Path $root 'python\python.exe'
$models = 'G:\sd-webui-forge-neo-aki-v1\sd-webui-forge-classic\models'
foreach ($solver in 'euler-a','dpmpp-2m') {
    & $py -I -B tools/comfy_bench.py --comfy "$root\ComfyUI" --models $models `
        --solver $solver --out "artifacts/comfy-solvers/$solver" --count 3
    if ($LASTEXITCODE -ne 0) { throw "ComfyUI benchmark failed for $solver" }
}
```

各目录保留首图 `comfy.png` 和完整报告 `results.json`。以下命令额外使用本机 [Forge 测试](forge-solvers.md) 和原生 CUDA 同参数运行的首图，复算像素差值。按实际运行位置调整后两组路径。

```powershell
@'
from PIL import Image
import numpy as np
from tools.compare import metrics

def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))

for solver in ["euler-a", "dpmpp-2m"]:
    target = rgb(f"artifacts/comfy-solvers/{solver}/comfy.png")
    for path in [f"artifacts/forge-solvers/{solver}/forge.png",
                 f"artifacts/round2/finalperf/{solver}/cuda-0001.png"]:
        print(path, metrics(target, rgb(path), image=True))
'@ | & $py -B -
```
