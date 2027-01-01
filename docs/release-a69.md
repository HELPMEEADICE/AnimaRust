# Windows x64 开发包 A69

**0.1.0-dev**，冻结于 `e17f181764c9b35be6bbe6620b322d964f2cc750`（`checkpoint/a69-release`）。在 Windows 的 RTX 4080 SUPER、驱动 621.14 上进行实机测试。此版包含 28 层大图 DPM++ 2M 的 CUDA Auto 选择和 Wan 解码归约修复。后续 Vulkan 大图融合、SM89 向量化和缓存回收实验均未进入这些包。

## 文件与独立运行

目录 `artifacts/mp/packages-a69`。源码用提交号验证，二进制用内嵌程序校验值验证。再次逐条核对 ZIP 与解压文件、CRC、SHA256、源码树路径和 Git 标识。记录保存在 `artifacts/mp/audit-pack-a69.json` 和 `artifacts/mp/verify-extracted-a69.log`。

| ZIP | 字节 | 文件数 | 程序 SHA256 或源码提交 |
|---|---:|---:|---|
| `AnimaRust-0.1.0-dev-source-e17f181.zip` | 4,146,359 | 407 | `e17f181764c9b35be6bbe6620b322d964f2cc750` |
| `AnimaRust-0.1.0-dev-win-x64-cuda.zip` | 9,347,562 | 474 | `9EF2933FCE43AD66E2ABCD94AAC12A57888DAA8AA3B1F1E0BA74A2A826E79AC9` |
| `AnimaRust-0.1.0-dev-win-x64-dual.zip` | 9,786,490 | 474 | `EC9E841913FB0F83D450770E11F279F388D8E43211AC99B56D6EA32CC9B60B10` |
| `AnimaRust-0.1.0-dev-win-x64-vulkan.zip` | 8,411,804 | 474 | `99DB4FD160DC6871FFC65A5122A1A33E1A45287014E75DFDC90817F4B6E73F72` |

```text
7713502B029EF18AE5F4E5DD673C316ED061AF8A01846D8587496FE430E280BC  AnimaRust-0.1.0-dev-source-e17f181.zip
97DEABD60EE7EC71C6B8AEC7FF182E357A356C77B7F4989C210EAF60D26B16B9  AnimaRust-0.1.0-dev-win-x64-cuda.zip
9819B055C3B419A3D3775432AD94842F4DEE100098B884E6CA694253CF4E8687  AnimaRust-0.1.0-dev-win-x64-dual.zip
B270AE26C02D0037A9DB2348E20C76E8F7BA17D17C7AFF84E70D49AC255936BD  AnimaRust-0.1.0-dev-win-x64-vulkan.zip
```

双后端、CUDA-only、Vulkan-only 分别解压，隔离 PATH。运行包不含模型、Python 或第三方 DLL。CUDA 需要驱动、cuBLAS 12 和 cuBLASLt 12，内嵌 PTX。实跑时的模块列表未见 NVRTC、Python、LibTorch 和 ONNX Runtime，Vulkan 程序未加载 nvcuda 或 cuBLAS。

- 四次 Precise 各 51 项通过，各 8 步 latent 全等。同一后端的双端与单端程序 PNG 一致。
- CUDA-only 和双端各以 Auto 实跑标准 28 层和 40 层。两次 55/55、两次 67/67 逐字节一致。
- 8 项原始记录见 `artifacts/mp/check-pkg-a69.log` 和 `artifacts/mp/nvme/smoke-a69`。仅离线复核可执行下列命令，指定同一提交，保留解压结果。

```powershell
./tools/package-all.ps1 -VerifyOnly -Output artifacts/mp/packages-a69 -Commit e17f181 -Extracted artifacts/mp/nvme/smoke-a69 -Python $py
```

## 解压后自由采样

只向双端程序传递请求和种子。分别由 `solver_matrix.py`、`mixed_matrix.py` 和 `sage_matrix.py` 核对各自独立参考。Precise 使用 `--exact-steps --vulkan-precise`。显式 FP16 独立于默认 BF16 和 SageAttention2。三者均保留原始阈值 `tools/fp16-flow.json`，SHA256 为 `cfad80791d24b260402db8b6abe5428d023c73b5aa5563dd8d1771cac3f329ee`。

| 目录 | 轨迹 | 通过项 | latent 步数 | 归档张量 | 指标 CSV SHA256 |
|---|---:|---:|---:|---:|---|
| `mp-matrix-a69-zip` | 20 | 1148 | 240 | 1348 | `65dd5f54887859a585ace33f2d2c3ec9de8ddd263214602d05e51ba8fe6a86db` |
| `precise-a69-long` | 4 | 220 | 48 | 260 | `db2a1ef998b9f39654295271613a548b5423248d70bbd0a5516addc6ef7a20a3` |
| `precise-a69-standard` | 16 | 864 | 176 | 1024 | `95b54171b77c5950d291a878ade21519d9eaffb90346c1dba695abbc34bc7566` |
| `sage-matrix-large-zip69` | 4 | 220 | 48 | 220 | `7fedfe6d1eb8c2be076f9c339651f194324d60d4944457524547a603cdefce56` |
| `sage-matrix-zip69-40` | 6 | 450 | 120 | 450 | `b3edca035a8c9a510b283b7f7cc81a03fea8d97db939be6802be36ae914750e9` |
| `sage-matrix-zip69-lora-28` | 2 | 110 | 24 | 110 | `d6aa88c1b5849c293fac70948091f6405e6fe05c6bb9375024b6c69ec84bdd05` |
| `sage-matrix-zip69-lora-40` | 2 | 134 | 24 | 134 | `288b03035c7fe433ff9edf8dc1cf3a60fe741767fc46a1fe99b9f1e66d1135d2` |
| `sage-matrix-zip69` | 9 | 567 | 180 | 567 | `59017228999c12c91b5935d820fa219f3cb44a60cdb478762aa2723abb167d7b` |
| `textmix-zip69-lock` | 2 | 110 | 24 | 130 | `4c5060ab414aa73aeb0f75d89772eb800ec7f10ae4f6340309ba1d25a54d3e2c` |

- **65 条轨迹共 3823 个节点通过，884 步 latent 全等。** 含 Euler、Euler A、DPM++ 2M、两种深度、社区模型、离线单 LoRA 与多 LoRA、文本混合 LoRA、长提示、串行与合批 CFG。不同路径的覆盖范围以表中各组为准。
- 默认 BF16 的 23 条轨迹共 1481 项与 Forge 同字节，含四种大图的 220 项。显式 FP16 的主矩阵 1108/1148 项、文本混合组 106/110 项同字节。Precise 的 1084 项中 1044 项最大绝对差为零，另 40 项为 VAE 和 RGB。是否达标和是否完全相同分别统计。
- 作为额外回归，`tools/release_matrix.py` 把历史 A62 包的 61 条轨迹以及独立 A68s 的四条大图轨迹锁定为九个目录清单。每份清单记录相对路径、文件长度和 SHA256。除评分节点外，还核对未单独计分的中间值。A69 的 4243 份张量、65 份 PNG 和 9 份 CSV 共 21,440,264,859 字节均一致。此项检验可重复性，不能代替独立 Forge 数值验收或证明运行程序身份。

原始矩阵在 `artifacts/mp/nvme`，摘要为 `audit-zip69-inventory.json`。复核使用后续主线提供的脚本，省略 `--out` 时不会写文件。

```powershell
& $py -I -B tools/release_matrix.py artifacts/mp/nvme --build 69
```

## 尚未验收的环境

冻结前 Windows 的 CUDA、Vulkan、双端组合完成构建和 Clippy，工作区 71 项 Rust 测试、155 项开发工具测试和 38 项实卡检查通过。Linux x86_64 与 aarch64 仅做交叉类型检查。未在 SM75、AMD、Intel 或其他系统对 A69 完成同矩阵验证。隔离 PATH 不能替代干净系统安装验证。其余发布条件见[路线图](../ROADMAP.md)，无稳定标签。
