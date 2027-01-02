# A88 Windows x64 本地开发包

源代码冻结于 `2c5ef84`。未打标签，未发布。保存在 `artifacts/a81/packages-a88`，可用 `tools/package-all.ps1 -Output <目录> -VerifyOnly -Commit 2c5ef84 -Extracted <解压目录> -Python <解释器>` 离线复核。校验器用 Python 标准库读归档。三个原生程序本身不依赖 Python。

|文件|SHA256|
|---|---|
|AnimaRust-0.1.0-dev-source-2c5ef84.zip|`C420182DF8FC7164D2F8026740A6329CB765F0D37DF91F599C345B3F18AB9BC5`|
|AnimaRust-0.1.0-dev-win-x64-cuda.zip|`C72B759E26026DFF767402C7B6F842DF29BC5DCB6CEB7CA9EA8BEC76A9154692`|
|AnimaRust-0.1.0-dev-win-x64-dual.zip|`E9AD2E43A67B3037B7F542A20B9522C7D378C69C1FA80CA196F85B0EA5D91CFF`|
|AnimaRust-0.1.0-dev-win-x64-vulkan.zip|`73C7FEB88FD7117D161F7659FD396B01B347CCF6EFFF62953B28C5B905F22C0D`|

## 解压检查

构建审计与解压后的二次审计相等。三种组合都从清理过 PATH 的独立目录启动，检查后端列表和已加载模块。CUDA 程序另提供驱动及 cuBLAS、cuBLASLt 12。未将系统 DLL、模型、图片、参考张量或开发工具打入原生 ZIP。实卡为 RTX 4080 SUPER，未在无开发环境的干净系统测试。

[逐组结果](benchmark/package-a88-smoke.csv)共十条轨迹、598 个计分节点和 120 个逐步 latent。对照分成以下三类。

- 四次 Precise 每次 55 项通过，12 份逐步 latent 全等。CUDA 和 Vulkan 的 RGB 最大通道差分别为 5 和 6。
- 双端和 CUDA-only 各运行一次 28 层、一次 40 层稠密 Auto，分别为 55/55 和 67/67 全等。与前一项合计八次的 PNG 均与 A87 对应结果相同。
- 两个 CUDA 程序各自运行显式 `--attention sage-int8`，按独立的 40 层 ConvRot256 参考核对 67 项，全等。核验实际执行计划、640 个量化布局、BF16 文本与解码权重。额外核对参考 RGB8 和 FP32 文件各自的哈希。稠密与 INT8 参考互换时，预检查会拒绝启动。

额外 INT8 三求解器矩阵首次选择了参考目录内的子目录，验证工具在启动前拒绝。该次保留 `matrix88.log`，重新运行使用独立的同级目录。解压检查不计作完整九组回归。

## 完整矩阵

在 `2c5ef84` 的冻结脚本上，使用本包解压出的双端程序，独立执行[九组自由采样](benchmark/a88-inventory.csv)。命令记录逐组复核了可执行文件和结果路径。65 张 PNG 与 4243 份二进制张量均重新生成。逐项比较使用独立的 Forge 参考，全部通过。额外的历史清单核对覆盖了 21,440,264,859 字节，含上述图片、张量以及九份计分 CSV，分别与原历史摘要及 A87 匹配。

|精度组|轨迹|通过节点|相同逐步 latent|
|---|---:|---:|---:|
|Precise 标准和加权长提示|20|1084|224|
|显式 FP16，含文本 LoRA|22|1258|264|
|默认 Sage，含单个和多个 LoRA 及大图|23|1481|396|
|合计|65|3823|884|

解压版 `anima-cli.exe` SHA256 为 `e3cbccec0dd0d4d2262952885adb65731bc6896fc761bf9a93f9179ec01ec481`。本地结果 `artifacts/a81/lock88.json` 的 SHA256 为 `d5a8fc1621a12ad842fd52bd09cc39207f35f85d37795dbb0471227f98ea5f15`。使用 `tools/release_matrix.py <矩阵父目录> --build 88` 可再次只读核查。以上结果不覆盖 A89 或 A90 实验代码。

## 显式 INT8 额外三组与独立剖析

`artifacts/matrix88b` 中 DPM++ 2M Normal 12 步、Euler Uniform 20 步、Euler A Simple 28 步分别通过 67、75、83 个节点。全部 225 项逐字节相同，含 60 份逐步 latent。与[原生 W8A8 实验](convrot-block.md)的计分 CSV 哈希相同，均为 `4c20a62ca78ade02944c21434eb060432d9a2a75c9108ad4828a292c48c9ca88`。本次独立程序从解压目录执行，未改原有九组参考或阈值。

另用 CUDA Event 测量两次请求。两张 RGB 均与 A86 对应的独立 Forge 输出相同。[第二张图明细](benchmark/a88-convrot-profile.csv)中，5840 个 ConvRot256 区间合计 951.83 ms。MLP 占 448.57 ms，自注意力输入投影占 177.10 ms，调制占 130.24 ms。每个区间覆盖原生量化、点积和还原，未分离这些子项。此处仅报告剖析数据。正式冷热配对结果另见 A86。
