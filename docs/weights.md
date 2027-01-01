# Anima 原生权重

`anima-cli inspect --model FILE --tensors` 打印实际组件、层数、存储类型、规范化名称和维度。识别以张量目录为依据，文件名只用于定位。运行时不会启动 Python、导出模型或改写原文件。使用期间请保持权重只读，勿截断或替换正在映射的文件。

## 本机模型目录核查

以下结果来自对本机 Forge Neo 权重头的检查。张量数不含 SafeTensors 的 `__metadata__`。完整出图与数值验证范围见 [数值验证](numerical-validation.md)。

| 文件 | 结构 | 张量数 | 结论 |
|---|---|---:|---|
| `anima-base-v1.0.safetensors` | 28 层 BF16 | 685 | 标准版 |
| `Anima-2.9B-preview-v1.safetensors` | 40 层 BF16 | 928 | 额外保存三个位置编码缓冲 |
| `silvermoonmixAnimaEvolved_v2329B_bf16.safetensors` | 40 层 BF16 | 928 | 社区微调，所有名称、维度和存储类型与 2.9B 对齐，首块 Q 矩阵内容不同 |
| `Anima-2.9B-preview-v1_int8_convrot.safetensors` | 40 层，640 个 INT8 线性层 | 2,208 | 每个量化矩阵配 F32 行比例和 U8 JSON 描述 |
| `Anima-3.8B-v1.1.safetensors` | 52 层 BF16 | 1,358 | 另有 190 个 `anima_v2_connector.*` 张量，尚未验证其专用语义连接器 |
| `qwen_3_06b_base.safetensors` | Qwen3 0.6B，28 层 BF16 | 310 | 词表 151936，隐藏宽度 1024 |
| `qwen_image_vae.safetensors` | Wan 系图像 VAE | 194 | 16 个潜空间通道 |

Forge 当前配置使用独立的 2.9B INT8、Qwen3 和图像 VAE。检查过的本地 Forge、ComfyUI 和 SD WebUI 模型目录中没有找到预装的三合一 Anima。以下两份公开 GGUF 是本次开发额外取得的验证样本，不随程序分发。使用模型前请核对各自模型卡与许可。

## 接受的布局

* 主干优先验收 28、40 层。输入矩阵 `x_embedder.proj.1.weight` 是 `[2048,68]`，每头 Q/K RMSNorm 宽度 128，对应 16 头。交叉注意力的 K/V 接收 1024 通道，MLP 中间宽度 8192。`llm_adapter.embed.weight` 是 `[32128,1024]`，后接六层适配器。本机 Forge 的 `backend/loader.py::process_anima` 将该适配器移入文本编码器，Rust 从原始 DiT 目录读取它。
* 主干支持无前缀、`net.`、`diffusion_model.`、`model.diffusion_model.` 及其嵌套的 `net.`。文本支持 `model.layers.*`、`layers.*`、`text_encoders.qwen3_06b.` 和 `text_encoders.llm.` 等前缀。VAE 接受无前缀、`first_stage_model.` 或 `vae.`。归一化后同名的权重会报错。
* SafeTensors 通过只读 mmap 定位单个张量。支持 F32、F16、BF16、E4M3FN、E5M2。FP8 支持原值、标量或逐输出行的 `weight_scale`、`scale_weight`，以压缩格式驻留显存。CUDA 按需解码当前矩阵，Vulkan 在计算块内部解码。两者均用 FP16 乘数与 FP32 累加，未使用硬件 FP8 GEMM。
* INT8 使用 `int8_tensorwise`，只接受带权重比例的矩阵。ConvRot 组长取自 `comfy_quant`。本机 256 通道组使用正规 H4 的四重 Kronecker 积除以 16，H4 仅副对角为负。GPU 在量化分支旋转激活，LoRA 使用原始输入。解码后第一块自注意力 Q 矩阵与同名 BF16 的余弦相似度为 0.99996605，这是量化损失检查。
* 小端 [GGUF v2/v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) 支持 F32、F16、BF16 与 [GGML](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) 的 Q8_0、Q4_K、Q5_K、Q6_K。读取时反转轴顺序，并按 [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF/blob/main/loader.py) 的 `comfy.gguf.orig_shape.*` 恢复原形状。拒绝越界、重叠、未对齐以及无法识别的块。CUDA 单行路直接执行量化矩阵向量积，多行路临时解码当前矩阵并用 cuBLAS，Vulkan 在计算块内解码。

## 真实 FP8 样本

[Bedovyy 标准版 FP8](https://huggingface.co/Bedovyy/Anima-FP8/blob/main/anima-base-v1.0-fp8.safetensors) 的 SHA256 为 `3d4a304753e671a77d56b95ebd56dde85d5b37452fa0d2b5a74e448efdeac72b`。2,609,414,678 字节。原文件含 435 个 BF16、250 个 E4M3FN、250 个标量 F32 `weight_scale` 以及 250 个 U8 `comfy_quant` 描述。加载器逐项核对类型和元数据，双端硬件测试还覆盖 E4M3FN 与 E5M2 每个有限码位。对照脚本独立用 PyTorch 将 FP8 展开成 FP32 并乘缩放后舍入到 FP16，真实整图结果见[兼容矩阵](compatibility.md)。E5M2 只有算子级结果。

## 真实 GGUF 样本

[Abiray 标准版 Q4_K_S](https://huggingface.co/Abiray/Anima-base-v1.0-GGUF/blob/main/anima-base-v1.0-Q4_K_S.gguf) 的 SHA256 为 `dfdc31a53edae35e1485c3f647214bc78ffb4fe3855f35a8946dd562fb0ccc3b`。目录实际含 450 个 Q4_K、60 个 Q5_K、169 个 F32 和 6 个 F16。用 Python gguf 0.19.0 分别独立计算每类首个矩阵的 F64 元素和，Rust 解码结果均在绝对误差 1e-6 内。四种块另有带位置权重的构造向量回归测试。

[n-Arno Anima-V1-Turbo-AIO-Q4_K](https://huggingface.co/n-Arno/Anima-P3-Turbo-AIO-Q4_K/blob/main/Anima-V1-Turbo-AIO-Q4_K.gguf) 的 SHA256 为 `8d94d08993514fae82d312b42c69ae3695f9b4ba72ad15374fb67580cebfba37`，文件大小 2,329,216,160 字节。实际含 431 个 BF16、280 个 Q4_K、168 个 Q6_K 和 310 个 Q8_0。sd.cpp 导出的 VAE 把五维卷积的输入和输出通道合并在一维中。加载器根据 VAE 特征矩阵和对应偏置的长度恢复了 61 个五维形状，无需改写数据。三组件的全部 1,189 个键和维度均与分离版一致。

在 RTX 4080 SUPER 上通过 CUDA 对这份 AIO 进行了单文件冒烟测试。只指定 `--model`，使用 512×512、Euler、8 步、CFG 1、seed 1234，成功输出 PNG。该测试验证三组件加载和端到端执行。随后加入三合一 Turbo 与风格 LoRA 的同权重逐层对照，两个后端均通过。参考使用 Python 的 gguf.dequantize 独立解码模型，两轮测试采用的原始文件一致。AIO SafeTensors 目前只做了小型组合前缀测试，未验证真实整合文件。

## LoRA

本机 81 份适配器的目录中有 75 份普通低秩配对，秩包含 8、16、32、48、64、128。其余 5 份为 LoKr 或 LoKr + DoRA，1 份为特殊引用适配器，当前不按普通 LoRA 应用。加载器支持 Forge 的 `lora_unet_`、`lora_te_`、`lora_te1_`、`lora_transformer_`，也能匹配点分隔路径和 PEFT 的 `lora_A`、`lora_B`（可带 `.default`）。名称匹配从目标权重生成别名，保留 `self_attn` 等内部下划线。

`load_lora` 返回匹配层、未命中模块和形状错误。每一对满足 down 为 `[rank,in]`、up 为 `[out,rank]`，系数为 `strength * alpha / rank`，缺省 alpha 等于 rank。依照本机 Forge 的 `backend/nn/anima.py::BLOCK_MAPPINGS` 与 `extensions-builtin/sd_forge_lora/networks.py::process_anima`，按最高 DiT 块号推断训练深度，再将 28 层适配器映射到 40 层。只训练早期层的稀疏适配器可能存在歧义。不能把超出底模层数的适配器反向裁剪。

两份真实样本按负强度 −1.25 加载，标准版分别命中 280 和 476 个目标模块。映射到 2.9B 或对应 INT8 后分别命中 400 和 596 个模块，后者包含 196 个 Qwen 目标。两份均无未匹配或维度错误。显式合并只对浮点底模使用。Precise 按行分块做 FP32 累加，最后一次舍入为 FP16。Auto 的离线合并保留源矩阵的 BF16 或 FP32 数值，先得到 FP32 增量，再缩放、舍入 FP16，逐个适配器加回 FP16 的临时副本。零强度直接跳过，不修改底模。实测一个样本在第一层 Q 投影上，相对于 FP64 未合并计算的相对 L2 为 0.00022885。INT8、FP8 和 GGML 使用运行时低秩分支，避免常驻整份解量化底模。

## 复现

以下命令只读取源模型。自行指定 `ANIMA_LORA` 为含第一层自注意力 Q 投影的普通 28 层 LoRA 样本。整合测试使用 Python 3.11 以上的标准库，仅调用本仓库的原生程序检查目录和可选的出图，不需要 Python 运行时依赖来执行原生推理。

```powershell
$env:ANIMA_MODELS = 'G:\sd-webui-forge-neo-aki-v1\sd-webui-forge-classic\models'
$env:ANIMA_LORA = 'D:\adapters\my-anima-adapter.safetensors'
$env:ANIMA_GGUF = (Resolve-Path 'artifacts/quant/anima-base-v1.0-Q4_K_S.gguf').Path
$env:ANIMA_FP8 = (Resolve-Path 'artifacts/quant/anima-base-v1.0-fp8.safetensors').Path
cargo test -p anima-loader -- --include-ignored --nocapture
cargo test -p anima-model native_projection -- --ignored --nocapture
cargo test --release -p anima-cuda packed_weights -- --ignored
cargo run --release -p anima-loader --example weight_bench -- "$env:ANIMA_MODELS\Stable-diffusion\anima-base-v1.0.safetensors"

cargo build --release -p anima-cli --no-default-features --features cuda
python -B tools/test_integrated.py --cli target/release/anima-cli.exe --models "$env:ANIMA_MODELS" --model artifacts/quant/Anima-V1-Turbo-AIO-Q4_K.gguf --render artifacts/quant/new-aio.png
```

`weight_bench` 先触碰映射的每个 4 KiB 页，再依次测试 515 个矩阵共 4,116,201,472 字节。开发机两次测得经完整 FP32 缓冲转换需要 12.762–17.775 秒，AVX2 + F16C 直接转换需要 4.528–4.984 秒，复用目标缓冲后需要 2.360–2.840 秒。测试时机器还有并行编译负载，结果只反映该次主机权重准备耗时，不含上传、GPU 执行或首次磁盘读取。所有 65,536 个 BF16 位模式已与逐值转换比较，非 NaN 结果逐位一致。无 AVX2/F16C 的平台走可移植逐值转换。
