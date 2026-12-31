# 更新记录

## 0.1.0-dev

### 已实现

- 以 Cargo workspace 提供 Rust 库、CUDA / Vulkan 双后端和独立 CLI，支持正负提示、权重、长提示、批量、取消、进度和 PNG 元数据。
- 原生 mmap 读取标准 Anima、2.9B、社区微调、INT8 ConvRot、缩放 FP8、GGUF 与整合权重。嵌入 Qwen 与 T5 词元化数据。
- 实现 Qwen3 0.6B、Anima 适配器、Cosmos 主干、CFG、四种 flow 积分器、两种噪声源和分块 Wan 单帧解码器。
- 同时启用多份 LoRA，可热切换、卸载、运行时低秩计算或浮点非破坏性合并。
- 提供 CUDA 在线及分片注意力、固定页上传、GPU BF16 转换和量化矩阵路径。Vulkan 使用离线着色器、设备池、子组归约与可选协作矩阵。
- 原生逐层验证与独立 Forge 部件参考。包含标准和 2.9B 固定配置复验、FP8 和 GGUF 同权重逐层验证、1024² 实图与低显存切换测试。

### 修复与限制

- 恢复固定页内存复用所需的同步事件。Intel 在 384 维注意力使用共享内存归约。实验 Vulkan 协作矩阵限定于完整 FP16 分块。
- 采样器差异、未验收格式和平台见 [兼容矩阵](docs/compatibility.md) 与 [路线](ROADMAP.md)。
