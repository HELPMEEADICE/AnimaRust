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

另用解压双端程序重跑独立 Precise 标准 16 条及长提示词 4 条。共 1084 节点通过，224 步 latent 全等。文本 LoRA 显式 FP16 双端 110 项通过。以上三组及默认 Sage 的两组单／多 LoRA 共五组指标 CSV 与历史 A69 SHA256 一致。完整发布矩阵须另核对全部九组。
