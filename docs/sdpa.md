# CUDA 高效注意力的数值验证

## 混合与精确实现

Auto 的 DiT 使用 16 行查询、最多 64 个键的在线 softmax，FP16 Q/K、概率及 V，FP32 统计和累加。512 键时仅跳过确认为零的 K、V 尾块，同时修正负最大值、重标度和分母。实际批次的最大值相互独立。新算子的真机对照使用 `cargo test --release -p anima-cli --test mixed -- --ignored --test-threads 1`。下文补偿乘积结果适用于 Precise。

在本机 RTX 4080 SUPER 上，[CUDA 内核](../kernels/cuda/sdpa.cu)对 40 组随机输入和 4 组真实模型输入的所有 FP32 输出都与 PyTorch 的 `EFFICIENT_ATTENTION` 逐位一致。测试直接调用 CUDA 内核，输入为同一组三个张量 Q、K、V，检查点在输出投影之前。上游网络的误差、Rust 调度选择和最终图像需另行[逐层验证](numerical-validation.md)。

## 适用范围

测试覆盖 SM80 及以上硬件所用的 `sdpa64`、`sdpa128` 两个入口。输入满足等头数、非因果、无掩码、无 dropout 和默认缩放。Qwen 的因果分组查询注意力、VAE 的其他头宽、SM75 和 Vulkan 都有各自的计算路径。本次仅在一台 SM89 设备上完成实测。不同显卡、编译器或 PyTorch 版本可能选择不同实现。

## 为什么分解乘数

PyTorch 2.10.0+cu130 的分析器把本机适配器样本的实际调用标为 `fmha_cutlassF_f32_aligned_64x64_rf_sm80`。即使关闭 CUDA matmul 的 TF32 开关，独立的注意力实现仍使用 Tensor Core。安装包中 `ATen/native/transformers/cuda/mem_eff_attention/gemm_kernel_utils.h` 对 SM80 以上的 FP32 路径选择了 `OpMultiplyAddFastF32`。

用单个 key 做对照可以直接观察这一差别。数学上此时 softmax 权重为 1，本机实测输出与原始 V 的最大绝对误差为 4.77×10⁻⁷。对真实适配器样本，逐元素串行 FP32 FMA 计算 QK 与 AV 无法复现输出。实验分别改变乘数拆分、三次矩阵乘法的次序、暂存累加的边界和 softmax 行和的归约次序，得到以下路径。

1. 对每个 FP32 乘数截去尾数低 13 位得到高位部分。用原值减去高位部分，再将残差的位表示加 `0x1000` 并清除低 13 位，得到第二个 TF32 乘数。
2. QK 和 AV 的每 8 个归约元素依次执行低位×高位、高位×低位、高位×高位三次 `m16n8k8` 指令，使用 FP32 累加器。省略低位×低位项，因此与完整 FP32 乘法存在数值差异。
3. 在每个矩阵块内，首段覆盖归约下标 0 至 7，随后每 32 个元素为一段。每段结束将暂存累加值通过一次 FP32 加法加入总和，再清零暂存。尾段按实际输入长度补零。对头宽 64 的 QK，这对应半开区间 `[0,8)`、`[8,40)`、`[40,64)`。
4. 每个 warp 负责同一头的 16 行查询。每个 key 块的宽度等于头宽。QK 先乘 `1 / sqrt(D)`，再乘 `log2(e)`，分别舍入。取每行至今的最大值后用 `exp2` 计算未归一化权重。最大值变化时，既有行和和输出累加值按 `exp2(旧最大值 − 新最大值)` 重标。
5. 每 32 列做一次部分求和。同一行的四个线程各自依次累加相邻的两个元素，每对之间跨度 8 列，再按 XOR 1、XOR 2 合并。按列块顺序更新行和。AV 使用未归一化权重，最终输出乘以 FP32 行和的倒数。

该顺序为匹配实测的浮点求值路径而选。举例来说，真实适配器首组自注意力仅交换两次交叉乘积的顺序，31,744 个输出中就有 75 个发生变化，最大绝对误差 7.15×10⁻⁷。

## 测量结果

Windows x86_64，驱动 621.14，RTX 4080 SUPER，PyTorch 2.10.0+cu130，NVRTC 13.0，编译目标 `compute_80`。测试时内核源文件的 SHA256 为 `04c6377f163498ae4894fe5e60d4599964e7d80ee62918e096ed82e21cb45a61`。

| 输入 | 头数 | 查询长度 | 键长度 | 头宽 | 比较元素数 | 位模式不同 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机 20 组 | 2 | 31 | 1–1024 | 64 | 79,360 | 0 |
| 随机 20 组 | 2 | 31 | 1–1024 | 128 | 158,720 | 0 |
| 适配器首层自注意力 | 16 | 31 | 31 | 64 | 31,744 | 0 |
| 适配器首层交叉注意力 | 16 | 31 | 29 | 64 | 31,744 | 0 |
| DiT 首层自注意力 | 16 | 1024 | 1024 | 128 | 2,097,152 | 0 |
| DiT 首层交叉注意力 | 16 | 1024 | 512 | 128 | 2,097,152 | 0 |

随机键长度为 1、5、7、8、12、19、29、31、32、33、53、63、64、65、97、128、129、256、512、1024，覆盖多个归约和分块边界。实际模型采用标准版 Anima、Qwen3 0.6B、默认湖景正向提示词、CPU seed 1234 和对应 512×512 图像的首步 latent，时间步为 1。脚本使用参考代码的真实网络定义和原生权重，在适配器和 DiT 中各采集第一次自注意力、交叉注意力的输入及输出，并检查这四次默认调用的输出与显式指定高效注意力后端一致。

## 复现

在仓库根目录运行[独立测试脚本](../tools/check_sdpa.py)，使用已有 Forge Python 环境。随机输入测试只依赖支持 CUDA 的 PyTorch、NVRTC 和驱动。添加 `--forge` 还会加载真实模型，需有[参考环境](numerical-validation.md)及其权重。所有 Python 代码仅用于开发验证。

```powershell
$root = 'G:\sd-webui-forge-neo-aki-v1'
$py = Join-Path $root 'python\python.exe'
$forge = Join-Path $root 'sd-webui-forge-classic'
& $py -B tools/check_sdpa.py --report artifacts/sdpa-random.json
& $py -B tools/check_sdpa.py --forge $forge --report artifacts/sdpa-full.json
```

脚本在当前 PyTorch CUDA 上下文中通过 NVRTC 编译仓库源文件，并按原生的 `[序列, 头, 头宽]` 布局调用内核。每次调用后同步 CUDA 流，拒绝未写满或含非有限数的输出。以 32 位整数视图比较位模式，同时记录最大绝对误差、平均绝对误差和 RMSE。检测到任一不一致时返回非零状态。脚本不评估吞吐量，也不会在设备不支持该路径时改用其他注意力实现。

## 混合分母的固定输入回放

以标准合批首层为例，先核对 Q/K/V、旧输出及 Forge 实际投影输入的 SHA256，再捕获未归一化分子、逐块指数与缩放。仅在这项独立诊断中重排分母。旧 CUDA 实现相差 238 / 2,097,152 个值。1,936 种顺序和 4 种除法组合中，序号 5 的两种近似倒数路径分别达到零差异。每条 lane 累加 16 项，用 FMA 缩放旧分母并合并新分块，最后跨 lane 按 XOR 1、2 合并。Vulkan 用两分量向量保存对应分组。稀疏 32 键前缀的第一个 64 键块需先补齐八个指数再更新后续分块。未经请求不在完整推理注入诊断数据。

```powershell
& $py -I -B tools/probe_mixed_softmax.py --inputs artifacts/mp/a5-cuda --expected artifacts/mp-forge/fp16/diag/dit.blocks.0.self_attn.output_proj.in.bin --out artifacts/new-softmax-report
```

完整结果保存在 `artifacts/mp/softmax-run2`。本实验只表明这些运算在该输入上复现了数值，无法从结果反推出闭源库所有内部实现细节。
