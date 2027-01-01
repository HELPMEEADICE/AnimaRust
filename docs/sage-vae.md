# SM89 上 Wan BF16 解码器的逐层验证

在 RTX 4080 SUPER 上，A46（`3cef395`）使用 `--precision auto --attention sage --memory high`，对标准版 512×512、12 步、CPU seed 1234 的三种自由采样，各 **55/55 个节点逐字节一致**。单独给解码器输入同一份 DPM++ 2M 末步 latent，**88 个实际执行节点、29 个独立归一化回放**全部匹配本机 Forge Neo。A45 在同一 latent 上还差 445 个 VAE 元素、170 个 RGB 通道值。

该结论限于这些输入、模型、软件版本和 SM89 CUDA 路径。Sage 在此处指整条可选推理路径。DiT 使用 SageAttention，Wan 解码器使用 BF16 空间 SDPA。没有据此验收其他种子、分辨率、LoRA、量化模型、SM75、Vulkan 或常规 Auto 路径。

## 数据和验收口径

本页原始目录均相对 `artifacts/mp/large`。参考使用 Forge Neo 2.34 默认配置、PyTorch 2.10.0+cu130、cuDNN 91200、CUDA 13.0。模型为 `anima-base-v1.0.safetensors`、`qwen_3_06b_base.safetensors` 和 `qwen_image_vae.safetensors`，使用 [Forge 脚本](../tools/forge_bench.py)中的湖边木屋正负提示，单图，合批 CFG 4，shift 1，无 LoRA。

- **固定输入**只读取 `bf16-block-01/step12.bin`，65536 个 FP32 数，SHA-256 为 `6f8c315ac87569ccee3b4ebf2b9b0b85341658e7d9af2720dacf3ae68befd2cd`。两端各自完成 Wan 通道反归一化和解码。Rust 的 [check_sage](../crates/anima-cuda/examples/check_sage/main.rs) 使用 `--vae` 调用 `Engine::decode_latent` 和 `Engine::quantize_rgb`。比较 `bf-vae-<版本>/check.csv` 的 VAE、RGB 两项，另以 `vae-native-<版本>` 核对内部 BF16 位模式。
- **自由采样**分别对照 `bf16-block-01`、`bf16-euler-01`、`bf16-euler-a-01`。CLI 从提示词、权重和种子开始，独立采样并解码。DPM++ 2M 配 Normal，Euler 配 Uniform，Euler A 配 Simple。[矩阵工具](../tools/sage_matrix.py)中的随机流重播只用于核验，未将参考 noise、预测或任何中间 latent 传给 CLI。
- [原始阈值](../tools/fp16-flow.json)保持不变。VAE 要求余弦相似度至少 0.995、相对 RMSE 至多 0.08，RGB 要求 PSNR 至少 32 dB、SSIM 至少 0.95。此处 9 组固定输入和 18 组自由采样都过阈值。下文保留每次未达到逐字节一致的结果。更早的自由采样超限记录见[历史验证](sage-validation.md)。

[结果表](benchmark/sage-vae-results.csv)逐轮记录节点通过数、逐字节一致数、VAE 差值、RGB 通道数和像素数。复核时重新比对每个节点的原始文件 SHA-256，并从 VAE 和 RGB 浮点转储重算两项指标，核验 PNG 解码得到的 RGB。每图有 786432 个通道值，任一通道不同的像素只计一次。PNG 的元数据和压缩字节不参与 RGB 判定。

## 固定末步的定位过程

[Forge 解码采集](../tools/trace_sage_vae.py)锁定了模型、latent、解码输入和输出摘要。五份 `bf16-vae-trace-01` 至 `05` 各记录 176 次激活，分别保存 23、6、14、24、19 份原始 BF16 数据。合用前检查来源、调用顺序、形状和所有对应激活的 SHA-256。Forge 在部分高分辨率层分条带计算，核对时裁掉重叠边缘，再按各条带实际负责的行拼接。存在完整父层输出时还会校验拼接摘要。176 次调用包含条带和算子诊断，不能和 Rust 的 117 个节点直接相除。

Rust 在 A39 至 A44 保存 14 个实际节点和 2 个归一化回放，A45、A46 保存 88 个实际节点和 29 个回放。融合的 norm + SiLU 只在额外回放中关闭 SiLU，使用当前层的原输入和权重，结果不回填生成路径。[逐层表](benchmark/sage-vae-nodes.csv)中的 `live` 和 `norm_replay` 分开计数。仅有摘要且不相等时，差异元素数、最大误差及首个 HWC 坐标留空。

| 固定输入实验 | 实际节点相同 | 回放相同 | 首个不同的实际节点 | VAE 差异元素 | RGB 差异通道 | 最大 RGB 差 | PSNR dB |
|---|---:|---:|---|---:|---:|---:|---:|
| A39 | 2/14 | 0/2 | decoder.conv1 | 381739 | 176313 | 23 | 52.328 |
| A41m7 | 2/14 | 0/2 | decoder.conv1 | 381739 | 176313 | 23 | 52.328 |
| A41m0 | 2/14 | 0/2 | decoder.conv1 | 368991 | 166982 | 26 | 52.574 |
| A41m2 | 2/14 | 0/2 | decoder.conv1 | 368991 | 166982 | 26 | 52.574 |
| A42 | 10/14 | 2/2 | decoder.middle.1.proj.in | 363241 | 162479 | 25 | 53.135 |
| A43 | 10/14 | 2/2 | decoder.middle.1.proj.in | 316559 | 128770 | 21 | 54.585 |
| A44 | 13/14 | 2/2 | decoder（采集子集） | 305781 | 120631 | 14 | 55.228 |
| A45 | 60/88 | 19/29 | decoder.upsamples.9.residual.4 | 445 | 170 | 1 | 84.783 |
| A46 | 88/88 | 29/29 | 无 | 0 | 0 | 0 | ∞ |

### 1×1 投影、偏置与 split-K

Forge 解码完成后，用相同的实际输入单独重放卷积。对 `conv2`、`decoder.middle.1.to_qkv`、`decoder.middle.1.proj` 三个 1×1 投影，先将 FP32 累加结果舍入 BF16，再加 BF16 偏置并舍入，均为零差异。在 FP32 中加完偏置才转 BF16，分别差 19900、1333860、440029 个元素。因此 [解码器](../crates/anima-cuda/src/sage/vae.rs)的 1×1 投影沿用无 im2col 的 cuBLASLt 乘法和单独偏置舍入。后续 1×1 层在输入已经不同的情况下仍可能产生较大差异。

A41 的三种归约掩码实验见 `artifacts/mp/bf-vae-a41m*.log`。m7 共 342 次 Lt 调用，12 次 split=2、10 次 split=3，均为 scheme=1。首个残差块的第一层 3×3 卷积 `decoder.middle.0.residual.2` 有 611869 个 BF16 字不同。m0 和 m2 在本机均选出 342 次 split=1，该层只剩 4344 个差异，首个空间卷积的 23 个差异仍在。最终最大 RGB 差从 23 增至 26，平均误差和 PSNR 有改善。A41（`262d833`）保留解码器独立的掩码 0，检查选定算法不拆分 K，避免以 BF16 保存未完成的 K 归约。

### 3×3 卷积与输出头

单帧因果卷积只取时间轴末片。A39 的 `conv2.in` 和 `conv2` 已对齐，`decoder.conv1` 的 1572864 个输出还差 23 个。独立的 PyTorch 展开矩阵乘法重放，在加偏置前差 114 个，按正确顺序加偏置后差 23 个。交换成 C8 分组或倒序遍历九个空间位置，分别差 46、41 个。

A42（`d361ca8`）为 64×64、16 输入通道、384 输出通道的 `decoder.conv1` 增加隐式 GEMM。每个 warp 负责 16×32 个输出，按行遍历九个位置，使用 BF16 `m16n8k16` MMA、FP32 累加，越界补零。输出在加偏置前后各舍入一次，省掉该层 im2col 和偏置中间缓冲。其余 384 输入通道的 3×3 卷积同时改用 64 通道分组，输入和权重以相同顺序打包。中间注意力的 QKV 至此逐字节一致。仅在 Python 中排列相同的通道分组无法保证后端采用相同算法，独立重放首个残差卷积时 C64 仍差 2307 个值。

A45（`81b05f2`）进一步按层选择分组。384 输入通道且边长为 64 或执行上采样时，以及边长 128 的 192→384 卷积，采用 C64。其余普通 3×3 卷积采用 C32。512×512 的 96→3 输出头使用 [rgb_b](../crates/anima-cuda/src/sage/vae.cu)，共享内存缓存含边界的 10×18 区域，每块算 16×8 个像素，按通道、再按九个位置依次执行三路标量 FP32 FMA。输出先舍入再加偏置。该轮 Lt 调用从 341 降至 309，固定输入 RGB 差异通道从 120631 降至 170。两项改动同时进入 A45，现有整图数据无法拆分各自的贡献。

### VAE 空间 SDPA

在 A42 的正确 QKV 上，`decoder.middle.1.proj.in` 即 SDPA 输出还差 4853/1572864。A43 把缩放拆为两次 FP32 乘法，先乘 `1/sqrt(384)` 再乘 `log2(e)`。每个 128 键分块按四组 32 键求和，FP32 更新行最大值和分母。PV 计算将概率舍入 BF16，分块从零开始 MMA，随后合并 FP32 部分和。该版各块都用 `fma(alpha, partial, round(beta * acc))`，差异降至 16 个。

A44（`382f88f`）在非末块改用 `fma(beta, acc, partial)`，末块保留 A43 的表达式，将分母倒数计入两个系数。SDPA、投影和残差全部匹配。A44 只记录至中间注意力和最终输出，仍有 305781 个 VAE 元素不同，无法据此定位尚未记录的上采样内部节点。

固定 Forge QKV 的独立扫描见 `artifacts/mp/vaetry.py` 和 `try-sdpa-01.log`。对默认指数、仅替换概率指数为近似指令、再替换最大值重缩放指数这三种选择，下表三次结果完全相同，共 18 项。数值是 SDPA 输出中不同的 BF16 字数。

| 分母倒数 | A44 分末块 FMA | A43 统一 FMA | 两次乘法分别舍入后相加 |
|---|---:|---:|---:|
| FP32 除法 | 0 | 16 | 18 |
| 近似倒数 | 2 | 18 | 20 |

### A45 至 A46 的最后一个归约差异

第一处 norm 采样在 64² 上，四乘四归约与整 warp 归约的 4096 个分母均匹配。若提前将 `sqrt(C)` 舍入到 BF16，缩放后会有 433293/1572864 个不同，因此缩放因子保留 FP32。早期样本无法区分两种求和树。

前三次上采样中，A45 首个可定位分叉出现在 `decoder.upsamples.9.residual.3` 的归一化回放，对应实际激活为 `.4`。原始 `check-vae-a45` 合用 01 至 04，实际节点 60 同、24 异、4 未判定，回放 19 同、6 异、4 未判定。8 个未判定节点是 upsamples 12 至 14 中各 residual 的 0、1 和 head 的 0、1。只有带边缘的整条带摘要不同时，不能直接断言裁剪后的有效行有差异。

第五份 Forge 采集补齐这 8 组的两条原始条带，并额外保存第 9 层 residual 的 2、3、4。用原 A45 转储复查得到 `check-vae-a45-full`，8 项裁剪后均不同。[逐层表](benchmark/sage-vae-nodes.csv)保留补采前后的判定。用 `trace_sage_vae.norm_candidates` 在真实 `.2` 输入上独立计算，256×256×192 张量中只有零起始坐标 (5, 203) 的分母不同。整 warp 结果为 1.3125，四乘四为 1.3203125。对应 `.3` 差 163 个 BF16 字、最大差 0.03125，`.4` 差 129 个、最大差 0.015625，两者首个不同的 HWC 都是 (5, 203, 0)。

A46 每个半 warp 负责一个像素。16 个通道链按步长 16 累加平方，以偏移 4、8、12 依次合并，再按 `(0+2)+(1+3)` 求和并广播。开方、除法、乘缩放因子、乘 gamma 的 BF16 舍入位置保持不变。A46 在 01 至 04 就能逐条带匹配全部 117 项，补入 05 后再按裁剪行核验，结果不变。

## CLI 自由采样及速度

分别核对 `sage-matrix-a40`、`a41`、`a42`、`a44`、`a46` 的 `metrics.csv`，以及 `sage-a45/*/check.csv`。A40 至 A45 每个案例 55 项通过、53 项逐字节一致，差异仅在 VAE 和 RGB。A46 三个案例的 165 项全部逐字节一致。A43 只有固定输入实验。DPM++ 2M 自由采样的 VAE 和 RGB 在对应各轮都与固定末步输出一致，其中 A40 对 A39，A41 对 A41m0。

| 版本 | DPM++ 2M PSNR dB | Euler PSNR dB | Euler A PSNR dB | 热 VAE 中位 ms | 热推理中位 ms |
|---|---:|---:|---:|---:|---:|
| A40 | 52.328 | 38.085 | 36.346 | — | — |
| A41 | 52.574 | 39.412 | 37.514 | 31.278 | 784.380 |
| A42 | 53.135 | 39.761 | 37.984 | 31.590 | 811.650 |
| A44 | 55.228 | 44.263 | 42.441 | 29.920 | 779.612 |
| A45 | 84.783 | 62.892 | 86.673 | 30.163 | 789.999 |
| A46 | ∞ | ∞ | ∞ | 29.673 | 786.072 |

A45 的 Euler 仍有 8203 个 RGB 通道值不同，最大差 12。只看固定 DPM++ 2M 的最大差 1 会低估其他轨迹的误差。A46 三组的 RGB 最大差均为 0，SSIM 为 1。

[时间表](benchmark/sage-vae-timing.csv)使用独立的 `bench-sage-a*/data.jsonl`，均为 DPM++ 2M、12 步、单进程 14 张，排除首张和 3 张预热，热样本为 seed 1238 至 1247。记录 CLI 的 CPU 墙钟秒数，按总体标准差和线性插值分位数统计。推理不含 PNG 保存。A40p 只有两张，未列热统计。A46 相对 A41 的解码中位数少 1.605 ms，整图中位数多 1.692 ms。各轮只有一次进程启动，未同时复测 Forge，不能据此认定端到端提速或严格同精度性能达标。诊断转储耗时包含额外分配、同步、回读和写盘，未纳入时间表。

## 离线复查

在仓库根目录用以下命令比较已保存的固定输入转储。`--out` 必须是新路径。将 `a46` 改成 `a45` 并选新输出目录可重现历史差异。比较工具在存在差异时以 1 退出，只有未判定项时以 2 退出。

```powershell
$py = 'G:/sd-webui-forge-neo-aki-v1/python/python.exe'
$root = 'artifacts/mp/large'
& $py -I -B tools/check_sage_vae.py --reference "$root/bf16-vae-trace-01" `
  --extra-reference "$root/bf16-vae-trace-02" --extra-reference "$root/bf16-vae-trace-03" `
  --extra-reference "$root/bf16-vae-trace-04" --extra-reference "$root/bf16-vae-trace-05" `
  --native "$root/vae-native-a46" --out "$root/check-vae-a46-repeat"
```

如需新采集，固定输入探针的参数为 `check_sage.exe <参考目录> --vae <新输出目录>`，在该进程设置 `ANIMA_SAGE_VAE_TRACE` 指向另一个新目录，`ANIMA_SAGE_VAE_TRACE_ALL=1` 启用全部 117 项。常规自由采样和计时需移除诊断环境变量。

## A66 大图固定输入与卷积归约核对

大图使用单独的四份 Forge 原始采样。先用 `tools/trace_sage_vae.py <原始采样> --large --save "*" --out <新目录>` 固定最后一步 latent。在 Forge Python 前加 `-I -B`。该模式锁定分辨率、模型、Forge 源文件、时间步、输入与输出摘要，检查原始轨迹及 112 次实际 Sage 调用。原先 512² 入口保留原有摘要。逐层验证使用 `tools/check_sage_vae.py --large-reference <原始采样> --reference <Forge 逐层目录> --native <Rust 逐层目录> --out <新目录>`，按宽高与每个模块的输入通道计算分条及重叠，另验端点。

独立算子探针 `check_sage.exe <Forge 逐层目录> --conv-orders` 使用完整检查后的 Forge BF16 输入逐条运行原生卷积。输出 JSONL 列出各通道分组的首个差异、数量、最大绝对误差和归属于该条的像素误差。外侧重叠部分的差异同样会判失败。该命令只核对形状、字节长度和元数据，运行前另由 Python 检查所有 SHA256。固定输入结果不参与后续层或自由采样。

768² 的 `artifacts/mp/large/forge-vae-a65-768x768-01` 共 263 份原始张量，清单 SHA256 为 `ce6061e75f414f1feb6486e940bec3a98e0cd221dcdec1f7240fd8da60b14303`。A64 原生解码前五个节点逐字节相同，首差 `decoder.middle.0.residual.2` 为 1178/3538944 个 BF16 值，第一个 HWC 坐标 (0,56,137)，最大绝对误差 0.015625。A66 的 37 层 73 次原始卷积中，10 次 96² 的 384→384 卷积均由 C32 变为 C64 后全等。另有 12 次 194×768 的 96→96 分条没有匹配项，首差均在第 192 行，即最后 1536 行 Lt 矩阵的开头。完整图 768² 的这一层刚好覆盖 72 个 8192 行矩阵。保留 `artifacts/mp/conv-orders-a66-768x768-01.jsonl` 全部失败，不能由此推断整图也使用 1536 行矩阵。
