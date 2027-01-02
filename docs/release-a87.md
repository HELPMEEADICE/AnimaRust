# A87 Windows 独立开发包

冻结点为 `6dbfe6b613d5f8fc83ab9da604837e23ece8f141`，版本为 0.1.0-dev。未打标签或发布。构建、解压、复核目录分别为 `artifacts/a81/packages-a87`、`smoke-a87` 和 `offline-a87.log`。三种原生 ZIP 与源码 ZIP 经 CRC、SHA256 和目录内容复核，解压后二次审计与构建审计一致。CUDA 运行需设备驱动和外置 cuBLAS、cuBLASLt 12。Vulkan-only 在清理 PATH 后运行，枚举到 4080 SUPER 和 Intel UHD Graphics 770，本轮只用前者推理。

|文件|SHA256|
|---|---|
|源码|D1C1EA040A323A1D97772D505AAA61A384DCFE5C899E9DA80013BD022AD211C7|
|CUDA-only|F217EE41A70832EA74FF59EE4404E7833B5A2A545E149F7F806FA317AD433C75|
|Vulkan-only|B872705C6AD0C70E37B45D66E68579994EA3409ACD226AA15F6D985556716739|
|双端|8AFD7AF4D59DB280B5DECDF85D9930959C233EFB44526489291F2CE07131F2CC|

## 数值与失败记录

512² Euler Uniform 12 步的独立 Precise 参考取自同一安装的 `tools/reference.py`，不注入噪声或中间结果。A84 在第 4 步首次偏离，最大绝对差 3.5762787e-7。A85 将 Uniform 统一按 CPU linspace 计算，解压检查通过，但另一套完整 Forge 混合参考使用 arange 除以步数。20 步 Euler 的第 9 步首次差 4.7683716e-7，第 17 步越过验收阈值。A87 按实际预测方式区分两套网格。保留原始失败和两个独立参考，未改阈值。

解压运行[八组检查](benchmark/package-a87-smoke.csv)。四组 Precise 均通过 55 项，12 步 latent 逐字节一致。VAE 和 RGB 存在非零差异。CUDA、Vulkan 的 RGB 最大通道差分别为 5、6，PSNR 59.26、59.28 dB，SSIM 均大于 0.99979。两个 CUDA 程序的默认 Auto 28 层各 55/55、40 层各 67/67 全等。每个后端的独立包与双端包生成的对应 PNG 相同。

另用解压双端程序重跑独立 Precise 标准 16 条及长提示词 4 条。共 1084 节点通过，224 步 latent 全等。文本 LoRA 显式 FP16 双端 110 项通过。以上三组及默认 Sage 的两组单／多 LoRA 共五组指标 CSV 与历史 A69 SHA256 一致。随后另行核对了完整九组。

## 九组自由采样

`tools/release_matrix.py` 复核 [A87 九组清单](benchmark/a87-inventory.csv)通过。解压双端程序分别运行 20 条 Precise、22 条显式 FP16 和 23 条默认 Sage。总计 65 条，3823 个计分节点通过，884 个逐步 latent 逐字节一致。全部 4243 份二进制张量、65 张 PNG 和九份指标 CSV 合计 21,440,264,859 字节，与冻结的历史清单一致。相同历史清单与通过独立 Forge 阈值是两项分开的检查。比如 Precise 的 RGB 对历史原生输出全等，对独立参考仍有上述非零误差。

第一轮补采 FP16 参考时，外部调度脚本把固定值 4 错当成可传的 CFG 参数，十个进程在解析时退出。确认十份原始配置的 CFG 都是 4 后，直接使用 Forge 采集程序的原固定值，按原提示、求解器、步数、LoRA 与 CFG 合批方式重新独立采集。保留原失败记录 `mp-matrix-a87-zip-failed-cfg`、`lock87.json` 与新清单 `lock87b.json`。从 Git 新建的工作树还暴露了自动换行导致的哈希变化。主线 `870c080` 固定历史文件字节，沿用原有 SHA256 和全部阈值。A87 的旧源码 ZIP 未重新打包。

## 同一 latent 独立解码

使用单独构建的验证程序，未把解码回放计入上面的 65 条轨迹。每组独立比较相同的最后一步 latent，各运行首次、三次预热、十次热请求。每个后端的 14 次输出均与自己的首次输出相同。两个参考的 latent 不同，完整哈希、冷热统计与误差见[结果表](benchmark/a87-fixed-vae.csv)。

|参考|后端|热中位数 ms|VAE 相对 RMSE|RGB 最大误差|PSNR dB|
|---|---|---:|---:|---:|---:|
|显式 FP16|Forge|22.84|0|0|∞|
|显式 FP16|CUDA|27.24|0.009101|43|49.33|
|显式 FP16|Vulkan|73.11|0.001036|6|62.35|
|Precise|CUDA|103.63|0.001955|5|59.26|
|Precise|Vulkan|121.41|0.001953|6|59.28|

512² SM89 默认 BF16 固定解码另对照五组原始诊断。88 项整网解码节点和 29 项归一化回放全等。768² 曾给方图误传矩形专用的 `--require-seams`，检查器在计分前拒绝。该次检查不计通过。

在新目录中对同一份 768² 原生轨迹和独立的 768² Forge 参考使用方图检查。88 项解码节点和 29 项归一化回放全等。日志为 `vae87-square.log`。矩形图仍要求额外条带边缘检查。
