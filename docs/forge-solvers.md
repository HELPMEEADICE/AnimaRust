# Forge Neo 的 Euler a 和 DPM++ 2M 基准

RTX 4080 SUPER 上，Forge Neo 2.34 的 Euler a / Simple 热运行整图平均 0.913 秒，DPM++ 2M / Normal 平均 0.895 秒。这里使用 Forge 默认的正负条件合并方式。每组只有两张热样本，不能据此判定两种算法的性能排序。

## 运行条件

沿用 [Euler 基准](forge-benchmark.md) 的隔离副本、标准版 BF16 源文件、Qwen3 0.6B、图像 VAE 和红色木屋湖景提示。Windows x64、PyTorch 2.10.0+cu130、CUDA 13.0，启用 Forge 原生 FP16 组件和 PyTorch 注意力，禁用 TF32 及 FP16 低精度归约。Qwen 与适配器的嵌入表保留 BF16。未替换线性层或解码器。原生 Rust 与 Forge 对激活的舍入方式仍有差别。

每组启用独立进程并独占 GPU。512×512、12 步、CFG 4、shift 1、图像批量 1、CPU 随机源，无 LoRA 或外部噪声。先生成种子 1234、1235、1236，再切到串行 CFG，复测 1235 和 1236。两组首图的 RGB 各自与单独进程的同种子预检完全相同。同种子的合并和串行 CFG 的 RGB 哈希有差异。

## 采样路径和时间步

[测试程序](../tools/forge_bench.py) 调用副本中的 `processing.process_images`，使用 Forge 自带的 Simple、Normal 调度器，不覆写这两个网格。只给原始采样函数加观测钩子，原样转发参数。每张图都验证实际传入采样器的 13 个 FP32 噪声水平和两路条件进入 DiT 的全部 12 个时间步。合并模式每步一次前向，每次两路，串行模式每步两次前向，每次一路。下列原始记录中的所有网格值均与 Rust `anima_sampler::sigmas` 导出的 FP32 位模式一致。

- [Euler a / Simple 原始记录](benchmark/forge-euler-a.json) 命中 `sample_euler_ancestral_RF`。从 1000 个训练时间点逆序按 `floor(i × 1000 / 12)` 取样，最后一次前向的时间约为 0.084，终点为 0。
- [DPM++ 2M / Normal 原始记录](benchmark/forge-dpmpp-2m.json) 命中 `sample_dpmpp_2m`。显式使用 Normal，在 1 到 0.001 之间取含两端的 12 个等间隔时间点，随后追加 0。

## 结果

整图从创建处理请求计至生成后 CUDA 同步结束，单独计 PNG 写盘。阶段时间由 CUDA 事件测得。热运行取两张均值，不写盘。每秒迭代按 12 除以平均去噪秒数计算。

| 采样器与调度器 | CFG | 种子 | 条件 s | 去噪 s | VAE s | 整图 s | 迭代/秒 |
|---|---|---|---:|---:|---:|---:|---:|
| Euler a / Simple | 合并 | 1234 | 1.0909 | 2.0559 | 0.2188 | 3.3791 | 5.84 |
| Euler a / Simple | 合并 | 1235、1236 | <0.0001 | 0.8774 | 0.0248 | 0.9135 | 13.68 |
| Euler a / Simple | 串行 | 1235、1236 | <0.0001 | 1.0711 | 0.0250 | 1.1075 | 11.20 |
| DPM++ 2M / Normal | 合并 | 1234 | 1.0493 | 2.1048 | 0.1688 | 3.3354 | 5.70 |
| DPM++ 2M / Normal | 合并 | 1235、1236 | <0.0001 | 0.8597 | 0.0238 | 0.8954 | 13.96 |
| DPM++ 2M / Normal | 串行 | 1235、1236 | <0.0001 | 1.0376 | 0.0248 | 1.0809 | 11.57 |

| 采样器 | 进程内初始化 s | 载入 s | 首图写盘 s | 进程工作集峰值 MiB | 设备分配峰值 MiB | 设备保留峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| Euler a | 8.136 | 1.695 | 0.032 | 11125.54 | 5603.07 | 5776 |
| DPM++ 2M | 7.961 | 1.669 | 0.041 | 11127.10 | 5603.07 | 5776 |

资源表统计前三张合并 CFG 的峰值。串行复测前重置 PyTorch 设备峰值统计，两组复测各为 5603.58 MiB 分配、5776 MiB 保留。Forge 的分配器与 Rust 设备计数范围不同。此处提供 Forge 端计时和真实网格核对，跨实现数值误差另见[采样器验证](samplers.md)。

## 复现

```powershell
$forge = 'G:\sd-webui-forge-neo-aki-v1\sd-webui-forge-classic'
foreach ($solver in 'euler-a','dpmpp-2m') {
    & "$forge/../python/python.exe" -I -B tools/forge_bench.py --forge $forge `
        --solver $solver --out "artifacts/forge-solvers/$solver" --count 3 --split-cfg
    if ($LASTEXITCODE -ne 0) { throw "Forge failed for $solver" }
}
```

省略 `--solver` 保留原有 Euler / Uniform 行为。两个新增选项只用于开发基准。
