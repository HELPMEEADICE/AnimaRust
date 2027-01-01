# Windows x64 开发包 A50

源码提交 `edee27e`，检查点 `checkpoint/a50-release`。本机为 RTX 4080 SUPER，驱动 621.14。版本为 **0.1.0-dev**。`artifacts/mp/packages-a50` 包含三种运行包和源码包。每个运行包均已复核所有条目、CRC、归档和程序 SHA256，解压内容与归档逐文件相同。源码包中的 Git 注释匹配完整提交号。

| ZIP | 字节数 | 文件数 | 程序 SHA256 或源码提交 |
|---|---:|---:|---|
| `AnimaRust-0.1.0-dev-source-edee27e.zip` | 3,892,112 | 378 | `edee27ecf1b4c02adc8e3770f651f1c5da040253` |
| `AnimaRust-0.1.0-dev-win-x64-cuda.zip` | 9,099,446 | 456 | `8E07529AAD37B8E09D1BB818023B50CA10A986BF4D6339F04980E0A06FC7ECF3` |
| `AnimaRust-0.1.0-dev-win-x64-dual.zip` | 9,517,328 | 456 | `73E3100810AE73942CAB4B52B38196AAA59A497DE28A4EB4EC739833883E39F4` |
| `AnimaRust-0.1.0-dev-win-x64-vulkan.zip` | 8,222,543 | 456 | `9800A7B39B80413CF8A79216E5EB6BB769959AABD71453A7211BB937CE442D4B` |

归档的 SHA256 如下。

```text
5AE951B0E866FD0AB81D585231B4BEDAAFCF10ED6EC987580C5DF52D9EA0A520  AnimaRust-0.1.0-dev-source-edee27e.zip
0B473DB257B6CE338C357076E5AB12C215F1F1712670CCEACB9D0FEC03E05018  AnimaRust-0.1.0-dev-win-x64-cuda.zip
2D42A42A298FDFAE830693EBFD691EF0519D16211CB292B5D71A0ACE60352F77  AnimaRust-0.1.0-dev-win-x64-dual.zip
AF4F75B27395EB626F1B0C3476F0D42C14AB205D37D74D73CC6BBC72D169FE01  AnimaRust-0.1.0-dev-win-x64-vulkan.zip
```

## 隔离运行

PowerShell 7 在新的目录中解压并核对设备、生成命令、输出摘要与采样时的模块列表。子进程 PATH 只保留 Windows 系统目录，CUDA 测试额外可访问 cuBLAS 12 与 cuBLASLt 12。运行包不含 Python、模型、DLL 或图片。采样未观察到 NVRTC 或 Python 模块。Vulkan 没有加载 cuBLAS 或 CUDA 驱动。Intel UHD 770 仅枚举。

```powershell
./tools/check-package.ps1 -Packages artifacts/mp/packages-a50 -Reference artifacts/solver-dpmpp-2m/ref -ExactSteps -SageReference artifacts/mp/large/bf16-block-01 -Out artifacts/new-smoke-a50
```

- 四次 Precise 出图各 51 项达标，8 步 latent 均逐字节一致。各后端在单端与双端包生成的 PNG 完全相同。
- 两次 CUDA 默认 Auto 出图分别由单端与双端包独立执行。高显存、12 步、标准模型，仅传入原始种子和生成参数。两次均走 SM89 BF16 SageAttention2，全部 55 个根节点与 Forge 默认参考逐字节一致。
- 原始记录在 `artifacts/mp/large/smoke-a50`，含两份 Sage 节点哈希清单、六组启动命令、模块清单和输出。归档检查记录在 `artifacts/mp/audit-pack-a50.json`。

## 双后端解压包的自由采样

三套参考独立核对，保留原始阈值。下表列出 `artifacts/mp/large` 内的各组目录。四份 `metrics.csv` 均与对应历史记录逐字节一致。

| 解压包 | 达标节点 | 对照版本 | CSV SHA256 |
|---|---:|---|---|
| `sage-matrix-zip50` | 567 | `sage-matrix-a47` | `49975fc13b071fcc5d9580d1807813ffd6fa5e10bd735095c09d799be72e3b37` |
| `mp-matrix-a50-zip` | 1148 | `mp-matrix-v33-zip` | `65dd5f54887859a585ace33f2d2c3ec9de8ddd263214602d05e51ba8fe6a86db` |
| `precise-a50-standard` | 864 | `precise-a32-standard` | `95b54171b77c5950d291a878ade21519d9eaffb90346c1dba695abbc34bc7566` |
| `precise-a50-long` | 220 | `precise-a32-long` | `db2a1ef998b9f39654295271613a548b5423248d70bbd0a5516addc6ef7a20a3` |

默认 Auto 的标准 SM89 路线共 9 组，567 项全部逐字节一致，包含 180 步 latent。显式 FP16 另有 20 组，涵盖 2.9B、Silvermoon、单个与多个 LoRA、串行 CFG 和长提示。1,148 项中 1,108 项逐字节一致，含全部 240 步 latent。其余 40 项为 VAE 与 RGB。Precise 另有标准与长提示 20 组，1,084 项达标，224 步 latent 逐字节一致。

工作区格式、Clippy、54 项常规测试、33 项显式实卡及模型测试和 116 项 Python 开发工具测试通过。三种 Windows 特性组合均单独构建并检查。Linux x86_64 与 AArch64 仅通过交叉类型检查。SM75 与其他厂商实卡、Linux 运行、完整量化计算和全部分辨率仍未验收。此包的自动 BF16 选择只覆盖 28 层，40 层走基础混合路径。
