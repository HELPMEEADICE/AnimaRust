# AnimaRust 开发约定

- 正式引擎使用稳定 Rust。禁止 Burn（含传递依赖）、Torch、LibTorch、ONNX Runtime、Python 运行时、外部推理进程和 CPU 冒充 GPU。Python 只允许出现在独立参考验证或开发工具。Forge 目录只读，运行对照时加 `-B`。
- 不要求预转换、合并或生成模型副本。必须以模型头、官方配置和本机 Forge 实现交叉验证。映射期间不得修改或截断文件。新增 unsafe 代码要在调用处说明边界、对齐、生命周期、同步和释放规则。
- `anima-tensor` 定义命令和尺寸约束。`anima-model` 共享所有网络逻辑。新增算子先检查长度溢出，再实现两端内核及实卡对照。Vulkan-only 编译不能链接 CUDA。GPU 资源属于对应引擎，禁止跨设备混用。
- 标准与 2.9B 已验证为 28 / 40 块，2048 通道，16×128，输入补零通道，2×2 patch，输出按照 (h,w,c) 解包。RoPE 44/42/42，split-half。时间步使用 flow sigma。Qwen3 0.6B 用 16/8 GQA，adapter 只对 T5 输出加权，短条件补零至 512。VAE 使用 Wan21 逐通道均值和标准差，单帧取因果核的最后一片。不得把 52 层 v2 connector 当作相同架构。
- 每个独立功能或修复使用 Conventional Commits。保持 README、CHANGELOG、ROADMAP、PROGRESS、docs 同步。禁止提交生成图片、模型、LoRA、中间 Tensor、密钥或缓存。CI 不上传模型或构建产物。
- 提交前运行 `cargo fmt --all -- --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace`。GPU 单测需显式运行 ignore 测试。修改模型语义或算子后在同种精度与同一噪声下复验。报告中分开记录算子测试、端到端测试和未验证路径。
