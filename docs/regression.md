# 22 组同权重回归

在 Windows x64、RTX 4080 SUPER 上，两端各 11 组测试均通过[固定阈值](../tools/fp16-flow.json)。共复算 **1,322 个节点**，其中 477 个与参考的最大绝对误差为 0。全部 PNG 的解码像素与对应的原生 RGB 转储完全相同。Rust 和 Python 两套指标计算结果的最大绝对差为 2.181×10⁻¹²。该差值只反映指标实现的一致性，模型误差按下表单独判断。

## 样本与构建

- CUDA 使用提交 `0fba718` 的单后端内嵌 PTX 版本，程序 SHA256 为 `d050133ae0ca991c19ea49c0a6c5f9a9c21aae24f28b665b0740a8364615d9eb`。
- Vulkan 使用提交 `4da8e1d` 的双后端程序，构建时设置 `ANIMA_EMBED_PTX=1`，程序 SHA256 为 `abc57d815f6467ff12bb0500fc9b6bf3d1bcadbf7945ca08c8c2b779e6ecd8f3`。本次运行采用默认 Vulkan 模式，所有原生报告的 `vulkan_precise` 均为 false，未用环境变量覆盖。
- 全部为 512×512、Euler / Uniform、shift 1、seed 1234。各组只注入其 Python 参考的初始噪声，此后独立迭代。常规模型用湖景木屋提示，12 步、CFG 4。带 LoRA 时强度为 0.6。三合一 Turbo 使用海岸灯塔提示，8 步、CFG 1、LoRA 0.35，内置文本编码器与 VAE。
- 每组与同一份模型和 LoRA 的独立 Python 参考比较。量化与浮点底模之间的质量差异、原生随机源重放、其他 GPU 和种子均不在本轮覆盖范围内。历史报告仍保留在 `docs/final/`。

## 逐层结果

每个链接给出最终 RGB 的 PSNR（dB）与 SSIM，并指向该组完整 CSV。旁列为最大绝对误差等于 0 的节点数除以总数。CUDA 合计 380/661，Vulkan 合计 97/661。全部正负分词 ID 和注入噪声均无误差。

| 模型 | CUDA | 无误差 | Vulkan 默认 | 无误差 |
|---|---|---:|---|---:|
| 标准版 BF16 | [46.997 / 0.997951](regression/cuda.csv) | 44/55 | [39.839 / 0.990526](regression/vulkan.csv) | 10/55 |
| 2.9B BF16 | [41.784 / 0.994769](regression/cuda29.csv) | 56/67 | [40.671 / 0.991083](regression/vulkan29.csv) | 10/67 |
| 2.9B INT8 ConvRot | [37.218 / 0.986056](regression/cuda8.csv) | 9/67 | [37.135 / 0.988135](regression/vulkan8.csv) | 9/67 |
| 标准版 BF16 + LoRA | [48.142 / 0.998053](regression/cuda_lora.csv) | 44/55 | [38.783 / 0.987460](regression/vulkan_lora.csv) | 9/55 |
| 2.9B BF16 + LoRA | [45.354 / 0.996666](regression/cuda29_lora.csv) | 56/67 | [42.921 / 0.994709](regression/vulkan29_lora.csv) | 9/67 |
| 2.9B INT8 ConvRot + LoRA | [42.671 / 0.994251](regression/cuda8_lora.csv) | 9/67 | [45.123 / 0.996260](regression/vulkan8_lora.csv) | 9/67 |
| 标准版 FP8 E4M3FN | [37.146 / 0.985769](regression/cudafp8.csv) | 44/55 | [35.564 / 0.980011](regression/vulkanfp8.csv) | 10/55 |
| 标准版 FP8 E4M3FN + LoRA | [45.628 / 0.997094](regression/cudafp8_lora.csv) | 44/55 | [44.386 / 0.996313](regression/vulkanfp8_lora.csv) | 9/55 |
| 独立 GGUF Q4_K_S | [44.823 / 0.995585](regression/cudagguf.csv) | 9/55 | [46.102 / 0.996447](regression/vulkangguf.csv) | 7/55 |
| Turbo 三合一 GGUF + LoRA | [53.769 / 0.999290](regression/cudaaio_lora.csv) | 9/51 | [45.101 / 0.997793](regression/vulkanaio_lora.csv) | 5/51 |
| 社区微调 silvermoonmix 2.9B | [49.237 / 0.998369](regression/cudasilver.csv) | 56/67 | [45.644 / 0.997092](regression/vulkansilver.csv) | 10/67 |

最低的 RGB PSNR 和 SSIM 同时出现在 Vulkan 的独立 FP8 底模上，仍高于 32 dB 和 0.95。各组最大相对 RMSE 如下。这里按每个阶段组内最差节点取值，含负向条件与负向预测。

| 阶段 | CUDA | Vulkan 默认 | 上限 |
|---|---:|---:|---:|
| 文本嵌入 | 0 | 0.000541 | 0.015 |
| 条件 | 0 | 0.001392 | 0.015 |
| 首块 RoPE | 0.00000605 | 0.00000968 | 0.005 |
| 首块注意力 | 0.00000759 | 0.00001963 | 0.005 |
| 各 Transformer 块 | 0.000609 | 0.000873 | 0.010 |
| 首步速度预测 | 0.000152 | 0.000262 | 0.002 |
| 各步潜变量 | 0.006186 | 0.010867 | 0.020 |
| VAE 输出 | 0.040809 | 0.049048 | 0.080 |

潜变量最大偏差分别出现在 CUDA INT8 第 12 步和 Vulkan 三合一 Turbo 第 8 步。所有节点还须符合各自的余弦或其他阈值。计算方法见[数值验证](numerical-validation.md)。

## 复核

[复核工具](../tools/verify_regression.py) 只用 CPU。它检查每份清单的完整阶段集合、采样参数、PNG 元数据和原生结果摘要，调用 [compare.py](../tools/compare.py) 从原始张量和 PNG 重新计算指标，最后用 [check_reports.py](../tools/check_reports.py) 核对 Rust CLI 的逐项结果。两套指标计算的容差沿用 1e-9。通过所有检查后才将 CSV 发布到新目录，拒绝覆盖旧结果。

在已按[参考流程](numerical-validation.md)生成 11 份 `artifacts/reference*` 清单和张量的机器上，先运行 [matrix.ps1](../tools/matrix.ps1)。下例的两个 exe 路径对应上述实测程序，按本地构建路径替换。已有运行目录时可以直接执行最后两条命令。

```powershell
$cases = 'standard','29','8','standard_lora','29_lora','8_lora','fp8','fp8_lora','gguf','aio_lora','silver'
$run = 'artifacts/round2/regression'
./tools/matrix.ps1 -Exe artifacts/round2/sparse.exe -Out $run -Backends cuda -Cases $cases
./tools/matrix.ps1 -Exe artifacts/round2/combo.exe -Out $run -Backends vulkan -Cases $cases
python -B tools/verify_regression.py $run --out artifacts/verified-regression
python -B tools/check_reports.py $run --reports docs/regression
```

最后一条命令将原生指标与本次已发布的 CSV 比较，仅适用于重放同一组记录。换设备或构建后，使用前一条命令独立验收新结果。
