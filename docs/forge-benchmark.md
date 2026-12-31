# Forge Neo 同参数文生图实测

Forge Neo 2.34 在 RTX 4080 SUPER 上连续生成三张 512×512 风景图，复用文本条件后两张平均每张 **0.883 秒**。默认合并正负条件，12 步去噪平均 0.846 秒。随后在同一进程中关闭合并，重复两个热运行种子，平均每张 1.033 秒。各配置只有两次热运行，顺序固定，结果仅描述本轮测量。

## 复现

使用本机受信任的 Forge Neo 安装和其已有 Python 环境，在 AnimaRust 根目录执行。先结束其他 GPU 计算任务。可用以下命令分别启动 [Forge 测试](../tools/forge_bench.py) 和 [原生测试](../tools/benchmark.ps1)。

```powershell
$root = 'G:\sd-webui-forge-neo-aki-v1'
$forge = Join-Path $root 'sd-webui-forge-classic'
$py = Join-Path $root 'python\python.exe'
& $py -I -B tools/forge_bench.py --forge $forge --out artifacts/forge-bench --split-cfg
./tools/benchmark.ps1 -Models "$forge/models" -Directory artifacts/native-bench -Cases cuda,vulkan
```

脚本在输出目录新建临时副本和数据目录，跳过原配置、扩展、用户脚本、环境安装、权重哈希和预览。模型按原路径只读加载。工作进程禁写 Python 字节码，使用离线模式和 Python 审计钩子，拦截针对原安装目录的常见写入和非本机网络连接。该措施用于保护已知环境，不能隔离不受信任的代码。运行后保留首图 `forge.png`、合并 CFG 的 `batched.json` 和含可选串行测试的 `results.json`。测试代码不参与原生程序的构建或运行。

## 同一输入和实际执行路径

- Windows x86_64，RTX 4080 SUPER，驱动 621.14，Python 3.13.11，PyTorch 2.10.0+cu130。文件系统可有缓存。
- 直接加载 `anima-base-v1.0.safetensors`、`qwen_3_06b_base.safetensors` 与 `qwen_image_vae.safetensors`。正负提示词取自原生测试，逐字记录在[原始报告](benchmark/forge.json)的 `infotext` 字段。
- 工作进程导入副本的 `webui.py` 完成初始化，使用 Forge 的模型选择与加载逻辑，逐张创建 `StableDiffusionProcessingTxt2Img` 并执行 `processing.process_images`。保留原始分词、文本编码、条件适配、CPU 随机数、采样、CFG、DiT、完整 VAE 解码和像素后处理。没有启动 HTTP 服务，计时不含浏览器、请求队列或网络传输。
- 图像批量为 1。种子 1234、1235、1236，512×512，Euler 12 步，CFG 4，`distilled_cfg_scale=1` 对应 shift 1。两个实现分别生成噪声，无外部注入或 LoRA。
- Forge 的 `Automatic` 会为流模型选择其他调度。这里通过 `modules/sd_samplers_kdiffusion.py` 所支持的 `sampler_noise_scheduler_override` 提供 13 个 FP32 时间点 `(12-i)/12`，终点为零。原版元数据仍显示 Automatic，PNG 另写入 Uniform 覆盖说明。前向钩子逐值核验两路条件实际进入 DiT 的全部时间步。默认每步一次前向、每次两路，串行模式每步两次前向、每次一路。

## 精度边界

本轮使用 Forge 原有的 `--fp16-unet --fp16-text-enc --fp16-vae --use-pytorch-cross-attention`。禁用 TF32 和 CUDA matmul 的 FP16 低精度归约，未打开 `--fast-fp16`。这些开关不能保证所有算子的内部精度都和 AnimaRust 相同。

- DiT 的 1,956,405,248 个参数为 FP16。实际安装的 `backend/nn/anima.py` 在进入各块前把残差流转为 FP32，使用 `torch.addcmul` 更新残差。注意力和 MLP 接收 FP16 输入，线性层和最终输出仍会舍入到 FP16。原生实现使用 FP16 矩阵乘数和 FP32 累加，保留 FP32 激活。
- 文本组件中 Qwen 的 151936×1024 嵌入表和适配器的 32128×1024 嵌入表保留 BF16。其余 542,232,064 个参数为 FP16。VAE 的 126,892,531 个参数为 FP16。
- 原版 `ForgeOperations.Linear` 直接调用 `torch.nn.functional.linear`，没有单独指定输出为 FP32 的选项。`--fp32-vae` 会同时改变权重和计算精度。为保留原版执行路径，未替换线性层或卷积。定位同一精度约定下的算子误差可参考[逐层验证](numerical-validation.md)。

## 用时与内存

| 正负条件 | 种子 | 条件 s | 去噪 s | VAE s | 整张 s | 写 PNG s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 合并 | 1234 | 1.0404 | 2.0355 | 0.1700 | 3.2599 | 0.0356 |
| 合并 | 1235 | <0.0001 | 0.8412 | 0.0245 | 0.8775 | — |
| 合并 | 1236 | <0.0001 | 0.8504 | 0.0257 | 0.8882 | — |
| 串行 | 1235 | <0.0001 | 1.0541 | 0.0251 | 1.0889 | — |
| 串行 | 1236 | <0.0001 | 0.9418 | 0.0231 | 0.9765 | — |

使用 CUDA 事件包围 `setup_conds`、`sample` 和 `decode_latent_batch`，保留原函数调用。首张各阶段包含按需上传。整张为请求对象构造、状态管理、完整生成和 CUDA 同步的墙钟时间，PNG 另计。合并和串行热去噪分别为 14.19 和 12.02 步/秒，按 24 步除以两次去噪总耗时计算。

工作进程内初始化 7.879 秒，模型加载 1.745 秒，首张处理和写盘合计 3.295 秒。三项相加约 12.920 秒，排除临时目录准备、解释器启动和测量钩子安装。工作进程从进入测试函数到完成前三张实测为 14.698 秒。含两次串行复测和进程退出，共 17.756 秒。

前三张的 PyTorch CUDA 分配峰值为 5603.07 MiB，保留峰值为 5776 MiB，Windows 进程工作集峰值为 11127.99 MiB。原生引擎与 PyTorch 统计口径有差异，详见[性能记录](benchmark.md)。

## 首图数值对照

下表以本轮 Forge 的种子 1234 输出为基准，使用 [compare.py](../tools/compare.py) 的 `metrics`，对比[原生历史计时](benchmark/timing.csv)对应的两张 PNG，使用 8 位 RGB 和 11×11 高斯窗口。两次独立启动 Forge 的同种子首图 RGB 像素完全一致。不同引擎有可测的像素差异，这些样本只用于量化该场景的端到端偏差。

| 原生实现 | 最大绝对误差 | MAE | RMSE | 余弦相似度 | PSNR dB | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA | 108 | 2.0666 | 4.5294 | 0.999532 | 35.0100 | 0.971992 |
| Vulkan | 92 | 1.8311 | 3.9626 | 0.999642 | 36.1712 | 0.978032 |

可对新一轮输出执行以下对照。

```powershell
@'
from PIL import Image
import numpy as np
from tools.compare import metrics

def rgb(file):
    return np.asarray(Image.open(file).convert("RGB"))

reference = rgb("artifacts/forge-bench/forge.png")
for backend in ["cuda", "vulkan"]:
    path = f"artifacts/native-bench/{backend}-0001.png"
    print(backend, metrics(reference, rgb(path), image=True))
'@ | & $py -B -
```
