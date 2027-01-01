# CUDA 计算与性能验证

## Auto 与 Precise

SM80 以上的 Auto 在启用混合注意力时使用 `mixed.cu` 的 FP16 MMA，头宽 64/128，FP32 累加及在线 softmax。SM75 保留原有 GPU 路径，尚缺本轮 Turing 实卡记录。使用 `ANIMA_PROFILE` 指向新文件，按[设备计时方法](performance-optimization.md)采集。下文描述补偿内核。

## 精确路径与打包

SM80 以上的非因果同头数注意力在头宽 64、128 时使用[分段补偿乘积](sdpa.md)。每个 warp 处理 16 个查询，分块更新最大值、分母和输出。每四个相邻 QK 分块共享拆分后的 Q，计算 AV 时共享拆分后的概率。在 RTX 4080 SUPER 上，1024 个查询与 1024 个键的内核耗时由 1702 µs 降至 656 µs，1024×31 由 172 µs 降至 29 µs。这里使用 16 个 128 维头、NVRTC 13、CUDA 事件和九组交替测量的中位数，GPU 非独占。完整工作负载单独计时。

短文本在适配器之后补零至 512 行。CUDA 对 512 键的实际 K 与 V 扫描一次，若第 32 或第 128 行之后全零，则省略对应乘法。零键分数仍参与最大值，分母按原先每 32 个键的顺序累加。若权重带偏置或长文本填满尾部，自动执行完整计算。`ANIMA_CUDA_DENSE_KV=1` 可禁用扫描。`padded_kv_matches_dense` 覆盖 0、1、31、32、33、127、128、129、512 行及仅有 V 非零的尾部。

使用 `ANIMA_EMBED_PTX=1` 构建时，NVRTC 在构建机生成 compute_75 与 compute_80 两份 PTX，均随程序嵌入。Windows 打包默认启用此配置，运行机只需相容的 NVIDIA 驱动及 cuBLAS 12 和它的依赖。使用 `tools/package.ps1 -RuntimeNvrtc` 或常规 cargo build 时改由运行机提供 NVRTC 12。Vulkan 独立包不编译 CUDA crate。实际验收覆盖 SM89，SM75 仅完成编译。

## CUDA Graph 实验

[独立测试](../crates/anima-cuda/src/graph_test.rs)捕获固定地址的 AdaLN、FP16 打包和 cuBLAS 2048×2048 投影。切换为两组不同输入，重放前主动清空输出，检查重放与直接调用逐元素相等。使用 `cargo test --release -p anima-cuda static_projection_graph -- --ignored --nocapture` 复现。实卡首次尝试中，普通分配器的事件依赖使捕获失效。改用私有流内、地址固定的缓冲区，所有传输和同步都留在捕获区外。

| 输入行 | 捕获及实例化 µs | 普通提交 µs | 重放 µs |
|---:|---:|---:|---:|
| 1 | 2838 | 26.09 | 17.56 |
| 384 | 615 | 44.66 | 41.01 |
| 1024 | 39 | 79.07 | 73.31 |

单行每轮 500 次，其余每轮 100 次，三个轮次取中位数，包含队列提交到同步完成。首次捕获包含驱动初始化效应。生产推理仍逐算子提交。若要在完整去噪循环启用图重放，还需把动态分配迁出捕获区，保证权重流送和 LoRA 热切换后不引用旧地址，并实测整图收益。

## 分片注意力

Turing、其他头宽和 `ANIMA_CUDA_SIMT=1` 可使用以下分片实现。

非因果、Q 与 KV 头数相同的长序列用两次 FP32 cuBLAS 分批矩阵乘法和一次行 softmax。输入保持 [序列, 头, 特征] 布局。以查询行切片，分数缓冲区上限为 64 MiB。512、1024、2048 或 4096 个键的行使用寄存器保存元素，沿用通用核的 256 线程分配、逐线程累加顺序、warp 归约、指数与除法。其余长度保留通用核。

L2 至少 64 MiB、16 头且头宽 128 时，512 个键配整倍数 1024 查询行，或 1024 个键配整倍数 512 查询行，分数上限降到 32 MiB。对 4096 个键，切得更小会降低矩阵乘法效率。VAE 的单头 384 维算例中，强制 32 MiB 会让 cuBLAS 的结果发生变化，最大绝对差约 2.24×10⁻⁷，因此保留原切片。

在 Windows x64、RTX 4080 SUPER 上测得以下微基准。每组先预热一次，再测同步点之间多次调用的平均值，表中为三轮均值的中位数，单位为微秒。对照为通用 softmax、64 MiB 上限。两组均启用 cudarc 设备事件。四个形状新路径与对照的最大绝对差均为 0。

| 查询行 × 键 | 头数 × 头宽 | 每轮次数 | 对照 | 新路径 | 分数上限 MiB |
|---|---|---|---|---|---|
| 1024 × 512 | 16 × 128 | 64 | 257.4 | 239.2 | 32 |
| 1024 × 1024 | 16 × 128 | 64 | 633.0 | 465.8 | 32 |
| 4096 × 512 | 16 × 128 | 16 | 1314.9 | 988.6 | 32 |
| 4096 × 4096 | 16 × 128 | 5 | 12604.8 | 12567.8 | 64 |

最后一行的差异小于轮间波动。此处未实测 Turing、Ampere 或其他设备。专用 softmax 无 SM80 指令要求。

## 同步与内存

每个 CUDA 后端实例独占一个流，对外仅提供不可变设备缓冲区。读回、拼接、算子调用先检查每个输入的所有者，拒绝跨实例共享。实例和缓冲区均不能跨线程发送。禁用 cudarc 事件追踪的范围仅覆盖设备内存分配，退出分配函数时即使报错也由守卫恢复。所有设备访问和释放在同一流有序执行，页锁定内存上传仍记录完成事件，复用前仍等待 DMA。未来多流实现必须先恢复事件追踪或显式建立流间依赖。

宽度 2048 的 AdaLN 激活首次用于完整矩阵的 FP16 GEMM 时，将转换结果存入激活自身持有的只读缓冲区，后续 Q、K、V 投影可复用。部分矩阵单独转换。缓存计入活跃字节数，随激活释放，避免设备地址复用时取到旧数据。

## 512×512 开关对照

以下是 CUDA 后端 `b2a5612` 对应的实测，使用共享 CFG 计算改造前的模型代码，两次条件预测各自计算时间嵌入、调制等。结果只用于本次开关对照。当前版本整图性能参见 [性能与资源](benchmark.md)。

同一 CUDA-only release 可执行文件，标准版 BF16、Qwen3 0.6B 和 Qwen Image VAE。每行独立进程执行 `tools/benchmark.ps1` 中的 CUDA 案例，Euler、Uniform、12 步、CFG 4、shift 1。种子依次 1234、1235、1236。表内按执行先后列出第二和第三张去噪耗时，单位为秒。

| 开启的优化 | 种子 1235 | 种子 1236 | 两张平均 |
|---|---:|---:|---:|
| 全部关闭 | 1.6393 | 1.6204 | 1.6298 |
| 注意力 | 1.4745 | 1.5235 | 1.4990 |
| 注意力、单流分配、投影复用 | 1.4751 | 1.4398 | 1.4575 |
| 注意力、单流分配 | 1.5307 | 1.4848 | 1.5078 |
| 注意力、单流分配、投影复用，再测 | 1.5946 | 1.5743 | 1.5844 |

五组的首张 PNG 的 SHA256 均为 `5a8eb11f7bada83b66cbc3257cb8653badd95c07440704052f9b0c039765c3ff`。每组第三张结束时活跃设备分配均为 4818.31 MiB，跟踪峰值为 5412.56 MiB，未计驱动、cuBLAS 工作区和池内空闲块。重复测量有波动，无法从这些数据确定单流分配和投影复用分别带来的性能收益。PNG 一致性仅衡量开关影响，正式精度验收还要与独立参考逐层比较。

## 复现

在装有 CUDA 运行库、cuBLAS、NVRTC 和驱动的机器上运行。微基准应独占 GPU。

```powershell
cargo build --release -p anima-cli --no-default-features --features cuda
cargo test --release -p anima-cuda -- --ignored --skip profile_attention --test-threads 1
$env:ANIMA_CUDA_TRACK_ALL = '1'
cargo test --release -p anima-cuda profile_attention -- --ignored --nocapture
$env:ANIMA_CUDA_TRACK_ALL = $null
./tools/benchmark.ps1 -Models $models -Directory artifacts/cuda-default -Cases cuda -Count 3
```

`$models` 指向含 Stable-diffusion、text_encoder 和 VAE 的模型根目录。环境变量按是否存在判定，恢复默认请清除变量。设置 `ANIMA_CUDA_BASELINE_ATTN` 会使用原始切片和通用 softmax。设置 `ANIMA_CUDA_TRACK_ALL` 会恢复设备分配的事件追踪。设置 `ANIMA_CUDA_REPACK` 会关闭投影复用。单独的 `ANIMA_ONLINE_ATTENTION` 可选在线注意力，数值路径不同，不用于上述比较。
混合精度的 MLP 第一层在 SM89 上使用经测量的紧凑写回。实现和回退条件见 [MLP 内核](../crates/anima-cuda/src/mlp.rs) 和[分组耗时](performance-optimization.md)。`ANIMA_CUDA_MLP16=0` 在本机恢复分离路径。其他 SM80 及以上设备仅在显式指定 1 时用于开发验证。Precise、SM75 不启用。
