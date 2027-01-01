# Qwen 文本 LoRA 验收

在 Windows x64、RTX 4080 SUPER 上用一份本机混合 LoRA 验证了标准版 Anima 的文本路径。该文件包含 280 个 DiT 目标和 196 个 Qwen 目标。每个 Qwen 层覆盖注意力的 Q、K、V、O 以及 MLP 的 gate、up、down，共 28 × 7 个目标。仅启用 Qwen 投影，测试其输出经过原始六层 `llm_adapter` 后的条件变化。未测试直接给适配器本身注入 LoRA，也未进行去噪、VAE 解码或出图。

## 方法

独立开发程序编译引入 `anima-model` 的真实 `network.rs` 和 `text.rs`，使用生产加载器检查整份文件的映射，确认没有漏配和形状错误，然后仅保留 196 个互异的文本目标，执行运行时低秩增量。网络初始化需要检查 VAE 目录。每个后端在同一网络实例上先运行未加载状态，再载入强度 0.8，最后替换为强度 0。每次都重新编码相同的正负提示。

独立 Python 参考只读取 Qwen3 0.6B、标准模型中的适配器权重和 LoRA 的 `lora_te_layers_*` 键，按本机 Forge 网络定义逐个查找目标，以 `strength × alpha / rank` 注入。两边使用 FP16 矩阵乘数、FP32 累加。正向提示使用 [reference.py](../tools/reference.py) 的默认红色木屋湖景，负向为 `low quality, blurry, worst quality`。正、负 Qwen 序列分别为 29、7 个 token，T5 为 31、9 个，最终条件均补零到 512 × 1024。

## 实测结果

验证程序从提交 `8fa5db6` 的干净源码构建，以便复现同一版本的 Vulkan 着色器。

所有三种状态的正、负 Qwen 和 T5 ID 均与参考完全一致。文本和条件通过 [fp16-flow.json](../tools/fp16-flow.json) 的既有门槛，余弦相似度至少 0.9999，相对 RMSE 至多 0.015。下表前五项指标比较强度 0.8 时的 Rust 与独立参考，末列用同一后端未加载时的值作基准，衡量启用 LoRA 后的相对 RMSE。相对 RMSE 等于误差 L2 范数除以基准 L2 范数。

| 后端 | 张量 | 最大绝对误差 | 平均绝对误差 | RMSE | 相对 RMSE | 余弦相似度 | 启用前后变化 |
|---|---|---:|---:|---:|---:|---:|---:|
| CUDA | 正文本 | 0.0341454 | 0.0006988 | 0.0010567 | 0.0002823 | 0.999999960 | 0.225366 |
| CUDA | 负文本 | 0.0132194 | 0.0005907 | 0.0009097 | 0.0002667 | 0.999999964 | 0.203518 |
| CUDA | 正条件 | 0.0014243 | 0.0000082 | 0.0000459 | 0.0010016 | 0.999999499 | 0.135441 |
| CUDA | 负条件 | 0.0009757 | 0.0000027 | 0.0000270 | 0.0010325 | 0.999999467 | 0.143787 |
| Vulkan | 正文本 | 0.0484792 | 0.0007425 | 0.0012251 | 0.0003273 | 0.999999947 | 0.225426 |
| Vulkan | 负文本 | 0.0197620 | 0.0007708 | 0.0011553 | 0.0003388 | 0.999999945 | 0.203479 |
| Vulkan | 正条件 | 0.0011673 | 0.0000083 | 0.0000456 | 0.0009942 | 0.999999508 | 0.135470 |
| Vulkan | 负条件 | 0.0011619 | 0.0000029 | 0.0000286 | 0.0010945 | 0.999999402 | 0.143695 |

归零后，两端的八份张量各自与未加载时逐字节相同。Vulkan 分配池保留空闲块，单独同步后无法直接比较驻留量。每轮调用 `trim()` 后，两端跟踪字节均从 1,084,700,672 增至 1,094,793,216，再恢复至 1,084,700,672。该测试只覆盖一次切换。

## 复现

准备同样命名的标准版模型、文本编码器和 VAE。将 `ANIMA_TEXT_LORA` 指向同布局的真实样本。以下命令从仓库根目录运行，输出目录必须尚未创建。Python 只参与开发参考和比对。日常推理无需构建此独立程序。

```powershell
$forge = 'G:\sd-webui-forge-neo-aki-v1\sd-webui-forge-classic'
cargo build --release --manifest-path tools/text_lora/Cargo.toml --target-dir target
& "$forge/../python/python.exe" -B tools/text_lora.py --forge $forge `
    --lora $env:ANIMA_TEXT_LORA --exe target/release/text-lora.exe `
    --output artifacts/text-lora
```

输出内的 `report.json` 保存逐张量结果、维度与阈值。样本、原始张量和本地路径不随仓库分发。
## 独立工具维护

A59 将独立工具接到新 `LoraMode::Online`，避免主工作区测试遗漏路径引用的接口变化。该工具有自己的 Cargo 工作区，单独执行 `cargo test --release --manifest-path tools/text_lora/Cargo.toml --no-run` 和 `cargo build --release --manifest-path tools/text_lora/Cargo.toml`。仅引入网络的一部分，独立构建会报告未使用的投影和缓存入口。双端的 base、active、zero 三次文本回归实测通过，报告 `artifacts/mp/large/qwen-oracle-01/report.json`。两端清理空闲池后都从 1,084,700,672 字节升至 1,094,793,216 字节，再恢复到原值。
## A61 文本与 DiT 联合合并

同一份秩 8、BF16 的 476 目标 LoRA，强度 0.8。独立显式 FP16 参考 `artifacts/mp/large/fp16-textmix-01`，两次增加诊断记录的采集分别为 `fp16-textmix-probe-02`、`fp16-textmix-probe-03`。保持原始种子、标准 512²、DPM++ 2M / Normal、CFG 4、Shift 1、12 步。两端完整出图后按原阈值逐节点对比。

- A59 双端第 11、12 步 latent 相对 RMSE 分别 0.030721、0.030654，未达标。失败数据在 `E:/AnimaRust-artifacts/2027-01-01-textmix-v59-lock`。另在 `textmix-v58`、`textmix-v59` 用 Auto 做的两次实验还有一条验证器错误，因显式 FP16 检查禁止 fallback 字段。原始错误全部保留。
- A61 修复[秩 8 归约](forge-precision.md)后，`E:/AnimaRust-artifacts/2027-01-01-textmix-v61-lock` 的 CUDA、Vulkan 每组 55 项全部达标，分别 53 项逐字节一致，首次非零差异均为 VAE。RGB PSNR 为 65.177、65.195 dB，SSIM 分别为 0.999895 和 0.999896。另在 `artifacts/mp/large/diag-mix-a61` 单独检查每层 Qwen 的 Q、K、V 和输出，28 层均与第三次参考逐位一致。
- CUDA Auto 采用带原因的 FP16 回退，`artifacts/mp/large/diag-auto-a61` 单独通过原生 validate，目录中 65 份二进制转储与显式 FP16 的 CUDA 逐字节一致。含文本的离线 LoRA 不自动进入 BF16 Sage。实卡热切换验证见[内存策略](architecture.md)。
