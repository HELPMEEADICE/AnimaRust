# Windows 混合精度开发快照 A19

提交 `b4cf56f`。本地目录 `artifacts/mp/packages-a19`，三种构建都由 `tools/package.ps1` 生成。另附 `git archive` 的对应源码和四个归档的 `SHA256SUMS.txt`。此快照版本为 0.1.0-dev。CUDA 需要驱动与 CUDA 12 的 cuBLAS、cuBLASLt。Vulkan 运行不需要 CUDA Toolkit。权重不随包分发。

```text
481D46169CB5CE50E4385E6208EE08C06F4CCF6B64251116CE8AAD4333E03589  AnimaRust-0.1.0-dev-source-b4cf56f.zip
B060A004E942418458C13392DDA08B4CF6FD4E2296BC9FE3763904B346B4AF30  AnimaRust-0.1.0-dev-win-x64-cuda.zip
A710FEE87BB1D82F39009319B2F6984B6E8DC91B657BEA6E7B7A89DF81DA5568  AnimaRust-0.1.0-dev-win-x64-dual.zip
B67C66796626B53D36E5742ED86884EB13E55F5036088CC87546EB96762033BF  AnimaRust-0.1.0-dev-win-x64-vulkan.zip
```

在新目录 `artifacts/mp/smoke-a19` 解压、复算 CLI 哈希、检查许可与禁止文件，并用受限 PATH 启动。双端包分别运行一次 CUDA 和 Vulkan，另两个包仅运行编译进来的后端。枚举得到 RTX 4080 SUPER，Vulkan 另发现 UHD 770。四次都使用设备 0，Intel 仅验证枚举。CUDA 可见两个 cuBLAS DLL，进程模块中没有 NVRTC、Python、Torch 或 ONNX Runtime。Vulkan 进程未观察到 cuBLAS。

四次均使用 `artifacts/solver-dpmpp-2m/ref`，仅提供 CPU 种子。Precise 每次验证全部 51 个节点，8 个 latent 逐字节相同。同一后端在独立和双端包中的 PNG 文件相同。不同后端元数据不同，分别核对哈希。复现时为 `-Out` 指定新目录。

```powershell
./tools/check-package.ps1 -Packages artifacts/mp/packages-a19 -Reference artifacts/solver-dpmpp-2m/ref -Out artifacts/new-smoke -ExactSteps
```

默认混合精度的[独立图像检查](precision-benchmark.md)、[实测性能](performance-optimization.md)和[完整轨迹](mixed-matrix.md)另行记录。当前缺省 Forge 的 BF16/SageAttention 组合、全尺寸性能矩阵及其他平台的运行验收仍未完成。
