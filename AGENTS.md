# AnimaRust 开发约定

- A97 使用 `anima-cli/experimental-sage-memory` 显式构建。调整显存生命周期时分别构建同一提交的基线和候选，运行 `tools/sage_text_switch.py` 正反序复核 0/2 次命中，再测 1024²。分别记录请求到 RGB、PNG、跟踪常驻量和整卡采样峰值，不能用解码收益代替整网计时。

- 从 A88 起，使用 `tools/check-package.ps1` 时在原有四组 Precise 和四组稠密 Auto 检查之外，另传 `-SageInt8Reference` 指向独立的 A86 40 层 W8A8 参考，核对双端与 CUDA-only 两组各 67 项。新工作树保留 `tools/fp16-flow.json` 的历史字节，不做换行格式化。

- 显式 `--precision auto --attention sage-int8 --memory high` 只覆盖 SM89 的 40 层 ConvRot256、512²、合批 CFG、无 LoRA。保持默认 W8A16 回退。固定双分支用 `check_convrot`，整网用 `mixed_matrix.py --devices cuda --sage-int8`，生成期间禁止回填诊断输入。单独复验 `convrot_cache` 和 `precision_bench.py --paired-requests --attention sage-int8 --memory high`。

- 本机开发文件、临时目录、编译与实验缓存均放 K 盘，外盘已有 Forge、权重和参考只读。旧 X 盘工作树缺失时保留 Git 登记。发行矩阵各组内拒绝链接、重解析点及额外张量。大图 Vulkan 反向复验用 `tools/vk_epilogue_pair.py --candidate-first`，仅有 A55 时显式提供 `--a55`，仍校验 A70 与 A70b 的全部对应摘要。

- 精度策略归 `anima-model::PrecisionPolicy`。默认 Auto 对通过筛选的 SM89 稠密 28/40 层请求走 BF16 + SageAttention，其余按模型、设备及请求回退并记录。稠密 28/40 层分别验证，按实际权重目录校验每块，不能把 52 层视为兼容。Sage 只支持完整匹配的十类 DiT 投影离线 LoRA，先按请求顺序在 FP16 权重上更新，最后转 BF16。保留合并、切换、失败回滚及卸载检查。显式 FP16 对照固定 --attention fp16。不得混用参考数据。Precise 复验须显式传 `--precision precise` 或兼容的 `--vulkan-precise`。
- 改动混合路径时以 `tools/mixed_matrix.py` 检验全部节点，按实际 CFG 形态配对，固定 latent 解码另用 `tools/check_mixed_vae.py`。SM89 混合自注意力每个 lane 依次累加四条间距 32 的通道，不能替换 Precise 的归约。GPU 独占执行，性能剖析与冷热基准分开。

- 长 Qwen 的因果掩码同时排除未来键的最大值与分母。可用 `ANIMA_TRACE_PROJECTIONS=1` 与 `ANIMA_TRACE_ALL_TEXT=1` 在单图模式导出 40 组注意力，固定输入回放仅用于诊断，自由采样仍与独立 Forge 轨迹比较。
- 正式引擎使用稳定 Rust。禁止 Burn（含传递依赖）、Torch、LibTorch、ONNX Runtime、Python 运行时、外部推理进程和 CPU 冒充 GPU。Python 只允许出现在独立参考验证或开发工具。Forge 目录只读，运行对照时加 `-B`。
- 不要求预转换、合并或生成模型副本。必须以模型头、官方配置和本机 Forge 实现交叉验证。映射期间不得修改或截断文件。新增 unsafe 代码要在调用处说明边界、对齐、生命周期、同步和释放规则。
- `anima-tensor` 定义命令和尺寸约束。`anima-model` 共享所有网络逻辑。新增算子先检查长度溢出，再实现两端内核及实卡对照。Vulkan-only 编译不能链接 CUDA。GPU 资源属于对应引擎，禁止跨设备混用。
- 标准与 2.9B 已验证为 28 / 40 块，2048 通道，16×128，输入补零通道，2×2 patch，输出按照 (h,w,c) 解包。RoPE 44/42/42，split-half。时间步使用 flow sigma。Qwen3 0.6B 用 16/8 GQA，adapter 只对 T5 输出加权，短条件补零至 512。VAE 使用 Wan21 逐通道均值和标准差，单帧取因果核的最后一片。不得把 52 层 v2 connector 当作相同架构。
- Uniform 有两份独立 FP32 网格。Precise 速度预测使用包含零端点的主机 linspace，完整 Forge 的混合路径先 arange 再除以步数。两者分别验证。不同工作树各用独立 Cargo target，避免复用其他分支的同名库。

- 数值回归沿用 `tools/fp16-flow.json`，不得为通过测试改阈值。自由采样只传种子。用 `tools/solver_matrix.py` 完整检验两对求解器与调度器，Vulkan 用 `--vulkan-precise` 报告精确结果，另列默认吞吐量。历史失败数据不得覆盖。逐层导出需要单图模式。
- Qwen、adapter、DiT 的归约顺序不同。DiT split-half 的 RMS 使用四组 32 通道统计。AdaLN 与 gate 的乘积要先舍入后相加。不能把补零的 512 键条件直接截到有效词元数，softmax 的最大值和分母都受影响。DPM++ 2M 的 log、exp、expm1 每个中间标量均会影响后续去噪。
- A69 及后续相同矩阵的额外复核用 `tools/release_matrix.py <目录> --build <编号>`。历史文件清单与独立 Forge 数值验证分别记录，不能以新运行输出更新旧基线。
- Windows 发布在构建机嵌入 compute_75、compute_80 和 SM89 DiT、VAE 的 PTX。Sage 注意力由 Rust 生成 PTX。执行 `tools/package.ps1` 后验证 ZIP 内容、哈希与设备枚举。在有 SM89 参考的主机上给 `tools/check-package.ps1` 添加 `-ExactSteps -SageReference <独立参考目录>`，确认四组 Precise 和两组默认 Auto。40 层新版还应提供独立的 `-Sage40Reference`，检查两个 CUDA 程序共 134 项结果。开发期 graph 抓取实验只覆盖固定地址投影。
- 每个独立功能或修复使用 Conventional Commits。保持 README、CHANGELOG、ROADMAP、PROGRESS、docs 同步。禁止提交生成图片、模型、LoRA、中间 Tensor、密钥或缓存。CI 不上传模型或构建产物。
- 提交前运行 `cargo fmt --all -- --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace`。GPU 单测需显式运行 ignore 测试。修改模型语义或算子后在同种精度与同一噪声下复验。报告中分开记录算子测试、端到端测试和未验证路径。
- 缺省 BF16 / SageAttention2、显式 FP16 / PyTorch 与 Precise 分开验收。SM89 定长算子复验使用 tools/sage_shapes.py 和 check_sage，保留全部九项位差。禁止据首块结果启用整网路径。
- 明确区分默认 Forge BF16/Sage 与显式 Forge FP16 的参考。SM89 试验用 `--precision auto --attention sage --memory high`。Sage 的 1024 行 K 平滑须匹配四向量、四 warp、16 个 CTA 部分和的归约次序。V 的零缩放通道必须输出有限零。更改算法后复测 `tools/check_sage_shapes.py`、全零 V 实卡测试及三种求解器自由采样。每次使用独立空的 trace 目录。
- Auto 的 Sage 决策在请求阶段完成。精度切换须同时作废文本、条件、权重与 KV 缓存。调用 `engine.prepare_precision(req)` 查看生成前的实际选择。历史显式 FP16 对照固定 `--attention fp16`，默认 BF16 对照用 `tools/sage_matrix.py --attention auto` 并核验真实 Sage 路由。两条参考不可混用。

- A62 之后的四种大尺寸先用显式 `--attention sage` 验收。运行 `tools/sage_matrix.py --large` 时参考须带 `--dispatch`，禁止混入 512 参考。大尺寸 K 归约另用 `tools/sage_large_shapes.py` 检查，真实首块可对 `diag/sage` 运行 `check_sage`。相同词元数的横竖图必须重建 RoPE，查询头步幅和有效行数不可混用。实卡切换测试为 `sage_spatial_cache`。

- 大图 Auto 走 `tools/sage_matrix.py --large-auto --attention auto`。明确区分 28 层 DPM++ 2M Normal 无 LoRA 的 Auto 门槛和显式 Sage。矩形固定解码用 `check_sage_vae.py --large-reference ... --require-seams`，保留两边各自的边缘行。相同种子和逐层比较均不得向自由采样回填参考数据。
