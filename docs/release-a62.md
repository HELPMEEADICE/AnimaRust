# Windows x64 开发包 A62

**0.1.0-dev**，提交 `df51122486b19d417ba29090b32d2366fe27d2d1`，分支检查点 `checkpoint/a62-release`。RTX 4080 SUPER，驱动 621.14。三个发行程序在解压后完成了 8 次隔离出图。双后端程序另通过 61 组自由采样，共 3603 项，836 步 latent 全部与各自的独立参考逐字节一致。

## 归档

本机目录 `artifacts/mp/packages-a62`。逐包检查 SHA256、ZIP 条目与 CRC，并将已解压内容与包内文件逐个核对。源码 ZIP 的 Git 注释和 398 个文件路径已与该提交核对。完整报告见 `artifacts/mp/audit-pack-a62.json`。

| ZIP | 字节数 | 文件数 | 程序 SHA256 或源码提交 |
|---|---:|---:|---|
| `AnimaRust-0.1.0-dev-source-df51122.zip` | 3,993,762 | 398 | `df51122486b19d417ba29090b32d2366fe27d2d1` |
| `AnimaRust-0.1.0-dev-win-x64-cuda.zip` | 9,183,253 | 471 | `387ADF32F3B98740547FD8F468ECE3683F023A43BEB2244CC2D08B03340B5AE5` |
| `AnimaRust-0.1.0-dev-win-x64-dual.zip` | 9,615,654 | 471 | `90D63C40F2D00609D99BD5DABF92B94E2CE420FDFC8327F9CAB06DC59EDA7286` |
| `AnimaRust-0.1.0-dev-win-x64-vulkan.zip` | 8,315,955 | 471 | `6BAF9AA545E61F923991EE96FAE187F67B66856F7729CF85AD0B16D78C39B899` |

```text
06280D6F6B51784EE4897C2D1355BF0F3EC5D67F55331E31F566315FD4B0CDB2  AnimaRust-0.1.0-dev-source-df51122.zip
60365D8A59C1BDEE1E6E03C02833239A27DC9D7FDB77FA05946CEA4FA7762321  AnimaRust-0.1.0-dev-win-x64-cuda.zip
E6BA9C17AADDBB61ED631A79D4F763099020833AF8C44896D69A8F27BEF9FA7B  AnimaRust-0.1.0-dev-win-x64-dual.zip
4A9CC9FE4D65C30A84CE9567D5D8AB69740D56EBE0A12C7E80796664F6F26DA5  AnimaRust-0.1.0-dev-win-x64-vulkan.zip
```

## 解压后运行

PowerShell 7 在独立目录启动各程序。PATH 仅含系统目录，CUDA 运行额外提供 cuBLAS 12 与 cuBLASLt 12。采样时的模块列表未出现 Python 或 NVRTC，Vulkan 测试未加载 CUDA 驱动或 cuBLAS。运行包不含模型、生成图、DLL 或 Python 环境。Intel UHD 770 只做了枚举。

```powershell
./tools/check-package.ps1 -Packages artifacts/mp/packages-a62 -Reference artifacts/solver-dpmpp-2m/ref -ExactSteps -SageReference artifacts/mp/large/bf16-block-01 -Sage40Reference artifacts/mp/large/bf16-29b-01 -Out artifacts/new-smoke-a62
```

- 单端和双端组合共四次 Precise，各 51 项通过，8 步 latent 全等。相同后端的单端和双端程序生成相同 PNG。
- 两个 CUDA 程序都以 Auto 选择 SM89 BF16 与 SageAttention2。标准版两次均 55 项全等，2.9B 两次均 67 项全等。
- 原始命令、模块清单、节点摘要、图像均在 `artifacts/mp/large/smoke-a62`。

## 以双后端程序独立生成

只传入种子和请求参数。分开使用本机 Forge 默认 BF16、显式 FP16 和 Precise 的历史参考。`tools/fp16-flow.json` SHA256 保持 `CFAD80791D24B260402DB8B6ABE5428D023C73B5AA5563DD8D1771CAC3F329EE`。

| 目录 | 轨迹 | 通过项 | latent 步数 | metrics.csv SHA256 |
|---|---:|---:|---:|---|
| `sage-matrix-zip62` | 9 | 567 | 180 | `59017228999c12c91b5935d820fa219f3cb44a60cdb478762aa2723abb167d7b` |
| `sage-matrix-zip62-40` | 6 | 450 | 120 | `b3edca035a8c9a510b283b7f7cc81a03fea8d97db939be6802be36ae914750e9` |
| `sage-matrix-zip62-lora-28` | 2 | 110 | 24 | `d6aa88c1b5849c293fac70948091f6405e6fe05c6bb9375024b6c69ec84bdd05` |
| `sage-matrix-zip62-lora-40` | 2 | 134 | 24 | `288b03035c7fe433ff9edf8dc1cf3a60fe741767fc46a1fe99b9f1e66d1135d2` |
| `mp-matrix-a62-zip` | 20 | 1148 | 240 | `65dd5f54887859a585ace33f2d2c3ec9de8ddd263214602d05e51ba8fe6a86db` |
| `precise-a62-standard` | 16 | 864 | 176 | `95b54171b77c5950d291a878ade21519d9eaffb90346c1dba695abbc34bc7566` |
| `precise-a62-long` | 4 | 220 | 48 | `db2a1ef998b9f39654295271613a548b5423248d70bbd0a5516addc6ef7a20a3` |
| `2027-01-01-textmix-zip62-lock` | 2 | 110 | 24 | `4c5060ab414aa73aeb0f75d89772eb800ec7f10ae4f6340309ba1d25a54d3e2c` |

首四行共 19 组，1261 项全等，含 28 层、40 层、Silvermoon、单个及多个离线合并的 DiT LoRA。显式 FP16 的 1148 项中 1108 项逐字节相同。Precise 的 1084 项中 1044 项最大绝对差为零。最后一行的文本和 DiT 联合 LoRA 在两端共 110 项通过，106 项逐字节相同。其余节点仍按原阈值检查。

前七行目录位于 `artifacts/mp/large`，最后一行位于 `E:/AnimaRust-artifacts`。对照记录在 `artifacts/mp/matrix-a62-audit.json`。第一行较 A47 新增 `dit_blocks` 字段，逐行核对均为 28，其余字段完全相同。其他七份 CSV 与各自历史文件逐字节一致。

## 构建检查与限制

冻结版本通过工作区格式、Clippy、60 项 Rust、133 项开发工具和 35 项显式实卡测试。CUDA-only、Vulkan-only、双端构建及 Clippy 分别通过。Linux x86_64、aarch64 只做交叉检查。SM75、其他厂商 GPU 和 Linux 真机尚未复验。此快照的 BF16 自动选择限制在 512²，并且需要高显存、合批 CFG 和受支持的稠密权重。大尺寸实验、完整原生量化计算、低显存与完整图捕获仍需单独验收。未创建稳定版标签。
