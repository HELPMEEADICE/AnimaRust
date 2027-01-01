# 混合精度性能矩阵

[precision_sweep.py](../tools/precision_sweep.py) 按固定顺序逐个启动[单项基准](precision-benchmark.md)。默认覆盖 45 组，五种宽高分别与 12、20、28 步及三对采样器和调度器组合。每次只运行一个子进程中的一组基准。请在独占 GPU、没有其他推理和编译负载时测量。

## 优先顺序和筛选

| 全局编号 | 宽×高 | 步数 | 采样器 / 调度器 |
|---:|---|---:|---|
| 1 | 512×512 | 12 | DPM++ 2M / Normal |
| 2 | 512×512 | 12 | Euler / Uniform |
| 3 | 512×512 | 12 | Euler A / Simple |
| 4 | 768×768 | 20 | DPM++ 2M / Normal |
| 5 | 832×1216 | 20 | Euler A / Simple |
| 6 | 1216×832 | 20 | Euler A / Simple |
| 7 | 1024×1024 | 28 | DPM++ 2M / Normal |

首次优先复核历史尺寸的三种采样器，接着覆盖中等尺寸、面积相同的两种长宽方向和最长步数。余下 38 项按像素数乘以步数从低到高排序。这是任务调度顺序，实际耗时以实测为准。选择 `--core` 仅保留表中七组，也可用 `--ranks` 指定任意全局编号。尺寸、步数、采样器与编号筛选取交集，保留原编号和顺序。

默认 `--forge-precision fp16 --precision auto`。Forge 显式 FP16 使用 PyTorch 注意力，本机 Forge 无参数配置走 BF16 和 SageAttention，需另起目录用 `--forge-precision default` 记录。[实测精度](forge-precision.md)与[逐层验收](mixed-matrix.md)独立于这批运行。各组依照单项基准执行三个独立冷进程、三张预热和十张正式热图。默认各运行 Forge、CUDA、Vulkan，完整矩阵共 2,160 张，包含预热。进程内依次生成，图片批量为 1。

## 运行

在仓库根目录运行。正式测量需要已构建的 `anima-cli` 和 `benchmark_inputs`，以及单项基准的 Python 环境与 `nvidia-smi`。仅检查计划和 CPU 测试时不调用 GPU，也无需加载模型或编译。

```powershell
$forge = 'G:/sd-webui-forge-neo-aki-v1/sd-webui-forge-classic'
$py = "$forge/../python/python.exe"
$run = @('-I','-B','tools/precision_sweep.py','--forge',$forge)
& $py -I -B tools/test_precision_sweep.py
& $py @run --plan-only --out artifacts/sweep-plan
& $py @run --ranks 1 --smoke --out artifacts/sweep-smoke
& $py @run --core --out artifacts/sweep-core
```

省略筛选即运行全部 45 组。若已完成前七组，可以在新目录运行余下 38 组。默认使用 `target/release` 下的程序，可用 `--exe` 和 `--inputs` 指定固定版本。模型、LoRA、正负提示、随机源、种子、CFG、显存模式、组件精度和抽样次数等单项参数放在 `--` 之后。低显存或其他需要串行 CFG 的配置须同时传入 `--serial-cfg`，使 Forge 和原生两端按同一方式运行。

```powershell
$remaining = 8..45
& $py @run --out artifacts/sweep-rest --ranks @remaining
& $py @run --out artifacts/sweep-wide --sizes 832x1216 1216x832 --steps 20 --solvers euler-a
& $py @run --out artifacts/sweep-serial --ranks 1 -- --memory low --serial-cfg --hot 20
```

每次都需要新的输出目录，不能写入 Forge 安装或以前的对照目录。若单独测量 Forge，可用 `--forge-results` 指定之前的矩阵根目录，工具按同名子目录匹配。只选一组时也可以直接给单项基准目录。底层程序会复核文件摘要、硬件、参数、样本和 PNG。复用测量的时间段不同，需保留两批环境记录。

```powershell
& $py @run --out artifacts/forge-sweep --engines forge --ranks 1 2 3
& $py @run --out artifacts/native-sweep --forge-results artifacts/forge-sweep --ranks 1 2 3
```

## 输出和恢复

- `plan.json` 保存全局编号、任务名、完整命令、解释器版本、工作目录和单项基准脚本摘要。`--plan-only` 只写计划、计划状态及空表头。执行时另选新目录。
- `status.jsonl` 逐条追加 UTC 时间和状态。先写 `planned`，启动后写 `running`，结束时写 `measured`、`smoke`、`failed` 或 `interrupted`。以每组最后一条为当前状态。发生失败时继续下一组，全部结束后返回非零。中断后可在新目录用 `--ranks` 重跑对应编号。
- `summary.csv` 汇集单项报告中的原始统计行，包含各引擎、冷启动、预热、热图和进程指标。不跨组重新平均。检查失败但计时完整的组仍保留统计，标记 `failed`。未生成报告的组保留一行失败状态，计时为空。
- 每组有单独的 `<任务名>.log` 和同名子目录，如 `512x512-12-dpmpp-2m`。其中 `report.json`、`images.csv`、`steps.csv` 和各进程子目录保存实际精度、内核、随机流检查、首图误差、逐张时间、设备采样和内存记录。

`measured` 只说明单项程序完成并通过启用的检查。`--smoke` 使用一张冷图和一张后续图片，单列为接线检查。首图 RGB、随机流复核与逐层数值回归的覆盖面不同，性能结论须另核对实际精度、缓存与全轨迹结果。
