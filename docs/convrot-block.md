# 40 块 ConvRot256 双分支诊断

适用于 512²、12 步 DPM++ 2M Normal、SM89、合批 CFG 的独立 Forge 默认采集。正式生成仍使用原有 INT8 存储和半精度乘数。这里的输入只来自首个去噪步的 block0。任何逐位结果都只说明这 16 个投影。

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
