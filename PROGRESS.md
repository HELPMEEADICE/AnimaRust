# AnimaRust 开发接续记录

## A100 已合入主线

按用户要求将 `adbd56d` 合入 `main`，沿用 A97 的显式构建开关 `experimental-sage-memory`，默认不启用。A98、A99 保留在实验分支。此次合并未构建或运行测试。[既有结果及限制](docs/cuda-a100.md)。

## 2027-01-02 23:16 A100 收尾，测试已停止

按用户要求停止全部本次测试并取消后续队列。主线已合并 A97（`cc389fb`，显式特性），A98、A99、A100 保留在实验分支。A100 为 `experiment/a100-sage-lifetime` 的 `adbd56d`。[结果及限制](docs/cuda-a100.md)。1216×832 固定解码追加计时中断，保留现场，不计入结果。A100 现场 Forge 计时与追加复测未运行。无待执行进程，无发布或推送。

## 2027-01-02 22:25 主线合并及 A100 构建

合并提交 `cc389fb`，父提交 `d178562` 和 `6385ffd`。默认与显式构建各通过 81 项工作区测试、Clippy，另通过 fmt、两种单后端检查、解码示例位级测试与 199 项工具测试。A98 正反序初测见[报告](docs/cuda-a100.md)。A99 在 `.local/a99` 完成 5 项 GPU 算子、512² 和 768² 固定解码，跟踪常驻量降低 504 MiB。A100 以合并提交建立 `.local/a100`，加入原位 QKV 排列和请求结束时释放条件与 KV，双配置构建与自动化测试已过。

K 盘工作区执行 `$r="$PWD/artifacts/a81"; Get-Process -Id 42720,23540 -ErrorAction SilentlyContinue; Get-Content "$r/gpu99.log","$r/repeat98.log","$r/gpu100.log","$r/extra100.log" -Tail 5 -ErrorAction SilentlyContinue`。PID 42720 依次跑 A99 自由轨迹、缓存和配对，PID 23540 等待它成功退出再复验 A98 异常、执行 A100、补充固定三种大图解码与本机 Forge。两实验工作树有待验证的源码，禁止并行启动第二个 GPU 任务。全部结束后收尾，无后续优化轮次。

## 2027-01-02 A97 合并与最后一轮范围

按授权将 `6385ffd` 合入主线，启用方式见 [README](README.md)。保留原有默认精度、缓存与解码策略。本次以 A100 为最后一轮，收尾时需区分主线与实验分支，分别报告命中和换词的请求时间。

## 2027-01-02 21:49 A97 双向计时完成

主线 `7f0adf8`。A97 实验分支 `6385ffd` 已完成全部配对。1024² 整卡峰值少 961 和 931 MiB，冷进程至首图快 0.59 和 0.64 秒。512² 缓存命中快 0.45% 和 0.78%，换词到 RGB 慢 0.05% 和 0.37%，包含 PNG 时换词较快。详见[完整记录](docs/sage-text-memory.md)。暂不变更默认路径。

PID 34272 正运行 A98，PID 42720 等待它正常结束后再运行 A99。先执行 `$r="$PWD/artifacts/a81"; Get-Process -Id 34272,42720 -ErrorAction SilentlyContinue; Get-Content "$r/check98.log","$r/gpu98.log","$r/check99.log","$r/gpu99.log" -Tail 6 -ErrorAction SilentlyContinue`。A98 的 VAE 计划缓存隔离、七种行数的空间注意力、向量及双舍入探针均已通过。A98 和 A99 的编译、测试和实卡队列均使用各自 K 盘工作树、独立目标目录和独立产物。禁止并行启动第二个 GPU 进程。每组到达 `switch编号-方向/audit.json` 后使用下文的 recheck-switch 命令复核，保存 0/2 命中两种条件的 RGB、PNG、分阶段分布与峰值。成功后单独提交实验分支。尚待单独比较实际 Forge、矩形固定输入与重叠行，以及发布复验。

## 2027-01-02 21:39 同流转换与 VAE 单独验证

主线 `569af52`。A96 已完成全部验证，23 条轨迹和 4 项缓存检查通过。60 对热解码全部更快，完整请求存在回退，请保留实验分支。详见[配对结果](docs/vae-tiles.md)。A97 已提交 `6385ffd`。设备端条件准备在 1024² 第二张图的 CUDA Event 区间共 0.0215 ms，原先两次合计 4 MiB 下载与一次 2 MiB 上传共 0.8878 ms。只回读 4 字节状态。每个 FP32 高 16 位搭配 8 种低位的有限值舍入、错误恢复和独立固定输入已测，23 条轨迹、1481 项及 396 步全等。正在验证缓存，正式计时仍待复核。

执行 `$r="$PWD/artifacts/a81"; Get-Process -Id 32056,34272,42720 -ErrorAction SilentlyContinue; Get-Content "$r/check97.log","$r/gpu97.log","$r/check98.log","$r/gpu98.log","$r/check99.log","$r/gpu99.log" -Tail 5 -ErrorAction SilentlyContinue`。三个工作进程依次执行 `vae97.py`、`vae98.py`、`vae99.py`，只在上一组正常结束后接手 GPU。A98 已完成重新构建和 197 项 Python 测试，尚未提交。A99 在 `.local/a99` 的 `experiment/a99-balanced-wan` 分支基于 A97 组合 A96 重排、仅 VAE 缓存计划与选择性文本权重驻留，保持 Qwen 注意力和 Adapter 为 FP32 缓存，只对三类 Qwen MLP 矩阵存源 BF16。未提交改动，见 `compile99.log`，通过 82 项 Rust 和 196 项工具测试。待核实首图只有 84 次 BF16 上传、168 次展开，实际常驻量变化以及换词和命中请求。计时后按下文 recheck-switch 步骤核验各组。

## 2027-01-02 21:08 显存、条件转换与 Wan 解码

主线 `6429104`，实验都未并入主线。A95 在 1024² 的两轮热解码分别快 9.62% 和 8.43%，连续进程整卡峰值少 961、962 MiB，热请求略快。512² 换词慢 0.56% 和 1.00%，故不启用。见[精度和时长](docs/sage-text-memory.md)及配对统计。A96 `2b24ed5` 原位排布七项行数、两种固定逐层对照和八轮共 256 次固定解码全等。相对默认实现，1024² 热解码快 17.23% 和 18.68%，相对仅关闭重排的对照快 9.76% 和 10.18%，见[完整报告](docs/vae-tiles.md)。九条标准与四条大图逐项通过。尚待 40 层及 LoRA、缓存和完整请求配对。

先执行 `$r="$PWD/artifacts/a81"; Get-Process -Id 30556,32056,34272 -ErrorAction SilentlyContinue; Get-Content "$r/check96.log","$r/gpu96.log","$r/check97.log","$r/gpu97.log","$r/check98.log","$r/gpu98.log" -Tail 6 -ErrorAction SilentlyContinue`。上述三个进程严格串行，下一组等待前组完成且末项计时明确成功。对应 GPU 脚本是 `$r/vae96.py`、`$r/vae97.py`、`$r/vae98.py`。下一步按下节的 recheck-switch 命令复核未生成额外 CSV 的已完成组，另读 `vae编号-timing-{forward,reverse}/deltas.csv` 和 `report.json`。主工作树 K 盘下的 `.local/a编号` 分别使用根目录 `target/a编号`。禁止在 GPU 配对期间构建，禁止并发启动其他 GPU 实验。

A97 分支 `experiment/a97-device-condition` 基于 A95 的 `3c15ff7`，未提交七份改动。保留原版 VAE 空间注意力，改为同一 CUDA 流在设备上检查并按负、正顺序打包两路 FP32 条件，回读一个状态字。A98 分支 `experiment/a98-wan-only` 基于 `3f381df`，未提交仅 VAE 的 `experimental-wan` 实验和配对工具。仅在 VAE 会话缓存 BF16 计划，组合向量化、原位残差和 QKV 重排，保留文本与 DiT 原路径。两组最初编译分别发现新测试闭包生命周期、诊断卷积调用漏传可选残差，已修复并保留失败日志。两个配置的编译、格式、静态检查、常规测试及工具测试已通过，查 `compile97b.log`、`compile98b.log`。分别待实卡验证后提交。

## 2027-01-02 20:36 固定解码配对与 GPU 队列

主线 `b42fe67` 新增[配对工具](docs/benchmark.md)，通过 fmt、clippy、80 项工作区测试、1 项示例位比较测试与 3 项离线工具测试，五组独立参考来源检查通过。历史 A95 的两组固定解码文件经新工具逐字核验。A94 的计划复用实卡和冷热结果见 [VAE 记录](docs/vae-tiles.md)，三种条件在反序时都未证明端到端保速。

主线不启用实验。分支 `experiment/a95-sage-memory` 位于 `.local/a95`，提交 `3c15ff7`，目标目录 `target/a95`。原始与组合编译、196 项工具测试、三项实卡算子、两组 88+29 固定解码已通过。768²、1024² 独立剖析中热请求跟踪常驻量均少 1034 MiB。标准版九条及大图四条轨迹通过。PID 45304 运行 `artifacts/a81/vae95.py`，正在 40 层自由采样，随后是 LoRA、缓存、换词和大图冷热。

分支 `experiment/a96-wan-layout` 位于 `.local/a96`，目标目录 `target/a96`，`ab421ae` 同步配对示例。另有三份未提交的 CUDA 改动，利用共享内存原位排布 16 行 QKV。见 `compile96.log` 与 `extra96.log`。默认及实验编译、工作区和 196 项工具测试通过。PID 30556 等待前一进程成功退出后独占 GPU。先对 7 种行数进行实卡比较。随后两组固定解码、独立事件、`decode96-isolated-*` 与 `decode96-stock-*` 各测两尺寸双向顺序，再执行整网和冷热。前者对照仅去掉 QKV 重排的 A95 特性组合，后者对照默认实现。

先在 K 盘主目录执行 `$r="$PWD/artifacts/a81"; Get-Process -Id 45304,30556 -ErrorAction SilentlyContinue; Get-Content "$r/check95.log","$r/gpu95.log","$r/check96.log","$r/gpu96.log" -Tail 6 -ErrorAction SilentlyContinue`，禁止重复启动。各组 `audit.json` 和亲和性记录完成后执行 `& $py -I -B "$r/recheck-switch.py" switch95-forward switch95-reverse`，A96 换编号。只核验尚未生成 `-recheck.csv` 的记录。核验五组 metrics.csv 和 A87 字节相等、每个热进程的 0/2 次条件命中、PNG、RGB、整卡峰值、RSS 与时长。全部写入限 K 盘。清理了本轮已完成分支的 Cargo 编译缓存，程序副本与原始记录仍在。足够大的重复成功张量按长度和哈希核对后共用 NTFS 文件，见 `verified-duplicates-*.csv`，均保持只读使用。

## 2027-01-02 19:57 显存与解码组合实验

队列运行期间另一个进程对主线执行 pull 和 push，主线从 `6265d32` 更新到 `508db74`。保留 `1564dbf` 的 Sage 诊断和测试切片改动。A92 `8c6651b` 和 A93 `c88c001` 的数值、缓存、两种请求及大图正反序已完成。详见[文本显存](docs/sage-text-memory.md)和[原位 VAE](docs/vae-tiles.md)。A92b 的亲和性未生效，A92c 逐进程设定和核对后补测，仍未稳定提速。均未合入默认路径。

先执行 `$r="$PWD/artifacts/a81"; Get-Process -Id 39216 -ErrorAction SilentlyContinue; Get-Content "$r/check94.log","$r/gpu94.log","$r/compile95.log","$r/gpu95.log" -Tail 6 -ErrorAction SilentlyContinue`。A94 的 `vae94p.py` 已通过计划复用实卡测试与 512² 固定解码，后续与 A91 比较。A95 工作树从 `508db74` 创建，独立分支 `experiment/a95-sage-memory` 截至 `b103a86` 已接入 A91、A93、A92 实验，另有 A94 计划复用和组合开关的未提交改动。用 `compile95.ps1` 构建同版原始与组合程序。GPU 队列空闲后再用 `check95.ps1` 检查 3 项算子、两组独立固定解码、剖析、自由采样、缓存和冷热基准。硬件独占和 K 盘路径约束不变。

## 2027-01-02 19:12 VAE 热测与当前队列

主线 `cb671b4` 上新增 [A91 全量实测](docs/vae-tiles.md)。1024² 两次解码中位数下降，热请求仍慢 0.29% 和 0.50%。四轮 512² 交替实测中 59/80 对解码更快，36/80 对请求更快。A91 暂不启用。A92 的 BF16 65536 种位模式、两种 FP32 投影与同卡重用检查通过。1024² CUDA Event 首图上传 257 个 BF16 矩阵、展开 514 次，次图均为零。跟踪量减少 1034 MiB，待换词时长和实际峰值。

各分支均从 K 盘根仓库的 `.local/a编号` 运行，和根目录的 `target/a编号` 一一对应，已完成两个特性配置的常规检查、工具测试和嵌入式 PTX 构建。A92、A93、A94 尚有本次未提交的修改。A93 从 A91 起点融合偏置和残差，A94 从相同起点单独试验 Sage BF16 的 Lt 描述符与算法缓存。A94 仅对正式计时的子进程固定逻辑 CPU 0–15，需核验每轮 6 个进程的亲和性，单独报告。

先执行 `$r="$PWD/artifacts/a81"; Get-Process -Id 22716,42860,39216 -ErrorAction SilentlyContinue; Get-Content "$r/check92.log","$r/gpu92.log","$r/check93.log","$r/gpu93.log","$r/check94.log","$r/gpu94.log" -Tail 5 -ErrorAction SilentlyContinue`。三个进程依次等待上一任务成功，GPU 测试严禁重启。依次检查 `compact92.py`、`vae93.py`、`vae94.py` 的结果。每个脚本会核验五组共 23 条独立轨迹与 A87 的指标表。每组结束后运行 `& $py -I -B "$r/recheck-switch.py" switch92-forward switch92-reverse`（其余两组改编号），复核每对输入、命中数、PNG 和两种计时范围。目录 `compact92-timing-*` 为相对 A88 的大图对照，`vae93-timing-*` 及 `vae94-timing-*` 为相对 A91 的大图对照。通过后仍须相对主线单独验证。

## 2027-01-02 18:55 VAE 和显存实卡复测

主线 `7f46732`。A91 分支 `0829a9a` 的向量加法、512² 和 768² 固定同源 latent（各 88 项与 29 项回放）、五组 23 条自由采样（1481 项，396 步）及 4 项实卡缓存测试均通过。大图包括两种矩形，未在本轮重采矩形固定解码的逐层参考。在 512² 交替请求中有 39/40 次解码更快，反序换词的总耗时仍慢 0.97%，已排两轮额外样本。A92 与 A93 的本地代码尚未提交，已完成独立编译、Rust 和验证工具测试，均未启用为默认路径。

使用 `$r="$PWD/artifacts/a81"; Get-Process -Id 39248,22716,42860 -ErrorAction SilentlyContinue; Get-Content "$r/gpu91.log","$r/check92.log","$r/gpu92.log","$r/gpu93.log" -Tail 5 -ErrorAction SilentlyContinue` 检查串行队列，切勿重复发起。39248 负责 1024² 计时。22716 等它退出后在 A91 复测换词，再在 `.local/a92` 测原始 BF16 文本缓存。42860 等前两者退出并检查结果后在 `.local/a93` 测 VAE 原位融合，相对 A91 对照。逐一检查 `$r/vae91.py`、`$r/check92.ps1`、`$r/compact92.py`、`$r/vae93.py` 和同名日志。失败时仅重跑失败项和其后未执行的步骤，输出必须换新目录。用 `& $py -I -B "$r/recheck-switch.py" switch91b-forward switch91b-reverse` 复核新增样本，已存在 CSV 时勿重复运行。Python 解释器取只读 Forge 的 python/python.exe。

K 盘空间有限。只对本次新生成且已全部验收的重复大张量做相同内容共享。A91 的 893 份新文件经大小、SHA256 和指标全等核对后和 A89 对应文件共用 NTFS 数据，节约 9,421,783,040 字节。清单 `verified-duplicates-vae91.csv`。将既有采集视为只读，禁止原位改写任何硬链接。A92 与 A93 的队列在空间不足时同样核对新文件。既有矩阵、历史失败、原始日志和发行包全部保留。

## 2027-01-02 18:31 A90 换词回退

主线在 `5395e55` 上补充[显存对照](docs/sage-text-memory.md)。A90 分支 `c81e285` 已复核独立工作区、5 项 GPU 测试与 1024² 全部 55 个节点。两次 1024² 同词热请求中位耗时降低 1.13% 和 3.06%，常驻跟踪量降低 2068.45 MiB。512² 换词生成耗时两次都增加至原版的 2.03 倍，20 对全部变慢。两轮交替试验 64 对 RGB 均一致。保留默认缓存，不合并 A90。

在 K 盘新建的 A91 / A92 独立构建目录分别通过开启和关闭特性的 Clippy 及工作区 Rust 测试（每次 81 / 80 项）。工具测试和嵌入 PTX 的发布构建继续运行。检查 `$r="$PWD/artifacts/a81"; Get-Process -Id 39248,21072 -ErrorAction SilentlyContinue; Get-Content "$r/run91.log","$r/gpu91.log","$r/compile92.log" -Tail 4 -ErrorAction SilentlyContinue`。39248 独占 GPU 队列执行 A91 的 `vae91.py`，21072 只编译 A92。A92 未排实卡任务，待 A91 结束且无其他实卡任务后再检查 `$r/compact92.py` 并从 `.local/a92` 执行。后续构建均使用 `CARGO_INCREMENTAL=0`、`CARGO_PROFILE_DEV_DEBUG=0`。旧运行进程均已退出，以下为历史记录。

## 2027-01-02 18:14 显存和 VAE 优先

主线起点 `99ccd92`。A88 已通过 `lock88.json` 的九组 65 条、3823 个节点、884 步和历史文件核对，另有手动 W8A8 的 225 项独立比较。见[开发包检查](docs/release-a88.md)。A82 两轮 64 对 RGB 均相同，反序后两尺寸的收益方向均翻转，保留在分支。见[网格报告](docs/vulkan-epilogues.md)。

- `.local/a89` 为 `de0fa5c`。Gate 与 AdaLN 合并在五组 Sage 回归的 23 条轨迹、1481 项、396 步均相同。1024² 热中位耗时比为 1.00352、0.96376。18:16 两轮 768² 实测和独立复核通过，比值 0.98052、1.00203，保留分支。详见[计时报告](docs/performance-optimization.md)。
- `.local/a90` 为 `71b7ad9` 加测试修改。首次 `cache90.log` 有四项通过，独立文本显存断言失败，实测多出 1 MiB。先以独立偏置运算验证惰性分配的 cuBLASLt 工作区，再检验两份条件仍恰为 4 MiB。保留首次失败。后续为 `cache90b`、`large90`、`evict90-*`、`switch90b-*`。
- `.local/a91`、`.local/a92` 均从 `99ccd92` 创建。A91 在 CUDA VAE 中按八个 BF16 向量化偏置和残差，整块写满时省去预清零。A92 为未验证的 BF16 原始文本矩阵常驻缓存，SGEMM 前在 GPU 上展开为 FP32。二者均未默认启用。各树用独立的 `target/a编号`，勿共用。
- 先执行 `$r="$PWD/artifacts/a81"; Get-Process -Id 4900,39248 -ErrorAction SilentlyContinue; Get-Content "$r/geometry89.log","$r/qa90b.log","$r/run91.log","$r/gpu91.log" -Tail 4 -ErrorAction SilentlyContinue`。4900 负责 768²，39248 等待前者退出，顺序执行 A90 复验和 A91 构建、数值与计时。不要重复启动。A92 尚无运行任务。全部新文件和临时目录在 K 盘。主线构建用 `target/a86-isolated`。

## 2027-01-02 17:39 串行实卡队列

K 盘根仓库为 main `1181f65`，无推送。A88 解压后的十组检查通过，见[独立包检查](docs/release-a88.md)。768² BF16 同一 latent 另以方图规则复核 88 项解码及 29 项归一化回放，全等。A82 1024² 首轮候选 8.7585 秒，基准 8.5790 秒，10 次均退化。两种尺寸总计 32 对 RGB 一致。等待反序结果再判断。

以下进程按顺序等前一个退出，不可重复启动。工作目录固定在 K 盘。先用 `$r="$PWD/artifacts/a81"; Get-Process -Id 27624,1256,33436,23628 -ErrorAction SilentlyContinue` 检查进程，再用 `Get-Content "$r/run88.log","$r/gate89.log","$r/recheck88.log","$r/reverse82.log","$r/qa90.log" -Tail 5 -ErrorAction SilentlyContinue`。

1. 27624 在分离工作树 `.local/a84-main` 的 `2c5ef84` 上运行 `run88.py`。FP16 二十条、Precise 二十条、四个大尺寸全部通过。40 层稠密矩阵运行中，随后是 LoRA、28 层和文本 LoRA。最后用 `tools/release_matrix.py $r --build 88` 核对，结果看 `lock88.json`。
2. 1256 等待上一步，以 `.local/a89` 的 `de0fa5c` 和 `target/a89` 运行 `gate89.py`。先用 `recheck88.ps1` 补跑 A88 的 INT8 三求解器和独立剖析，再验证 A89 的算子、固定首块及预测、剖析、五组 Sage 整网和正反序计时。不能以编译通过代替实卡。A89 的编译、fmt、Clippy、80 项非忽略测试通过。
3. 33436 等待 A89 完成后调用 `reverse82.ps1`，从 `.local/vk-a82` 的 `2d07751` 反向执行 Vulkan 1024²、768² 对照，输出 `pair82c`。首次有效记录为 `pair82b`。
4. 23628 等待反序测试，再调用 `qa90.ps1` 验证 `.local/a90` 的 `71b7ad9`，独立 `target/a90`。新实验仅在 Sage 编码结束后驱逐文本权重，保留两个条件。80 项非忽略 Rust 和 194 项 Python 测试通过。实卡要求换词、重载、取消、LoRA、显存、1024² 和正反序计时，另有 `switch90b-forward`、`switch90b-reverse` 测量真实换词成本。
5. 17:39 时 K 盘余约 22 GiB，监控后续写入。不得将临时文件转移到其他盘。若容量不足，先核实已结束编译的独立 scratch 目录，保留原始轨迹、失败日志、参考、二进制、打包文件和已登记工作树。A89、A90 均为非默认实验分支。

## 2027-01-02 17:20 A87 矩阵与 A88 本地打包

主线已返回 K 盘根目录，`6c441a0` 合入 A86 显式 W8A8，`2c5ef84` 增加解压时的独立 W8A8 核验。四份 A88 ZIP 位于 `artifacts/a81/packages-a88`。只完成构建期离线检查，待独立实卡和完整矩阵。合入时 fmt、Clippy、Rust 80 项及 Python 189 项通过。主线工作目录用 `$env:CARGO_TARGET_DIR="$PWD/target/a86-isolated"`。原工作树 `.local/a84-main` 已干净地分离并固定在 `2c5ef84`，供 A88 调用冻结脚本。

- [A87](docs/release-a87.md) 的 `lock87b.json` 通过，65 条、3823 节点、884 步、4243 份历史张量、65 份 PNG、9 份 CSV。FP16、Precise 的独立 VAE 完成。默认 BF16 512² 解码 88 项与归一化回放 29 项全等。768² 首次误用矩形专用参数被拒，使用保留的方图原生轨迹复核，不覆盖原日志。
- `.local/vk-a82` 保留 `2d07751`。A82 768² 同卡配对通过，热请求 3.86830 对 3.86468 秒，6/10 次候选更快。1024² 尚在运行。A89 在 `.local/a89` 的 `experiment/a89-gate-ada`，起点 `2c5ef84`，未提交试验仅以 Cargo feature `anima-cuda/experimental-gate-ada` 启用。待实卡，不作默认修改。
- 以下是当时的串行队列，勿重启。先执行 `$r="$PWD/artifacts/a81"; Get-Process -Id 21008,41864,27624,37520 -ErrorAction SilentlyContinue` 和 `Get-Content "$r/next82.log","$r/check88.log","$r/run88.log","$r/vae87-square.log","$r/build89.log" -Tail 4 -ErrorAction SilentlyContinue`。21008 负责 A82，41864 接手 A88 解压及 INT8，27624 随后从分离工作树运行 `run88.py`，不重新采集参考。37520 在 A82 退出后执行 CPU 端方图核验和 A89 的独立 target 编译及常规测试。等所有 GPU 进程退出后，才可在 A89 工作树开始 `cargo test -p anima-cuda --features experimental-gate-ada gate_ada_rounding_and_cfg_offsets -- --ignored --test-threads 1` 和 `& "$r/probe89.exe" "$ref/bf16-block-01" --block`。

## 2027-01-02 A88 集成检查点

根目录从主线 `10033ac` 建立 `integration/a88-convrot`，准备合入 `experiment/a86-w8a8` 的 `2f13ab7`。主线在 `.local/a84-main`，Vulkan 网格在 `.local/vk-a82` 的 `2d07751`。仅使用 K 盘写入，缺失的十个登记工作树保持原样。根目录 target 为 `target/a86-isolated`。原参考与 Forge 只读。

- [A86](docs/convrot-block.md) 的原生探针复现全部 16 个投影，CUDA 全网核对 225 个节点、60 份 latent 和 30 次独立抽取。连续生成和拒绝后的缓存恢复通过。16 对 Forge 同条件计时和 RGB 核对无误，热中位比 0.85290，连续进程整卡多 946 MiB。仅显式 W8A8，无默认更改。
- A87 的独立参考首轮 FP16 采集命令多传了固定的 CFG 参数。失败输出保留为 `mp-matrix-a87-zip-failed-cfg`。改为核对历史 CFG 等于 4，按原值重新独立生成全部十份参考。原始九组复核在 `lock87.json`。新结果核对 `lock87b.json`。A82 首次配对同样因 Git 自动换行破坏阈值文件哈希而在计时前退出。主线 `870c080` 将原始字节直接入库，八项清单单测通过。阈值未变。
- `tools/cross_linux.py` 在 `artifacts/a81/linux-qa87` 生成并复核六份 ELF，Linux 未运行。以 `--out "$r/linux-qa87" --verify-only` 重查。
- 17:09 时 `$r="$PWD/artifacts/a81"`，PowerShell 30836 按序执行 `retry87.py` 及固定 latent VAE，21008 等待它退出后启动 A82 的 `pair82b`。先查 `Get-Process -Id 30836,21008 -ErrorAction SilentlyContinue` 和 `Get-Content "$r/retry87.log","$r/vae87.log","$r/next82.log" -Tail 5`，不得重复执行。下一步用独立目录重建并检查含显式 INT8 的开发包，不得将 A87 结果作为该包的验收。

## 2027-01-02 A81 CUDA 完成与 A84 开发包准备

主线在 K 盘临时工作树 `.local/a84-main` 合入 `a4e058b`，随后 `e86ec86` 隔离独立包的驱动缓存。固定 612 项和 [23 条自由轨迹](docs/benchmark/sage-a81-regression.csv)的 1481 项全等，396 步 latent 全等，134 次随机数生成经独立检查。闭环见 [A81 报告](docs/sage-stores.md)。正式配对脚本为 `tools/sage_lt_pair.py --same-plan`，反向另加 `--candidate-first`。两轮报告 SHA256 为 `ebda51ff352402733f4a48b8ed2b53841e751075971bca935288fabd9535eacf`、`b9df22dd7592e533205a40df34a212067b65f09b6285697d7e25d4559241fd4e`。

A82 的 `4163481` 增加两种网格的配对测量。开启指定开关后 Vulkan 10 项实卡通过。独立网格候选在关闭大图融合时通过 768²、1024² 共 110 个显式 FP16 节点，性能待测。A83 在 `71f1eb4` 保留首个 W8A8 原生诊断，参考回放通过，原生量化有误，勿启用。

已在工作区统一声明 AGPL-3.0-only，第三方声明见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 2027-01-02 A87 双参考 Uniform 与独立开发包

主线冻结于 `6dbfe6b`。临时工作树 `.local/a84-main` 负责主线，`.local/vk-a82` 负责网格，根目录为 `experiment/a86-w8a8`。各工作树必须各用独立的 K 盘 Cargo target，避免相同包名、版本和相对路径命中其他工作树的旧库。根目录实验使用 `$env:CARGO_TARGET_DIR="$PWD/target/a86-isolated"`。所有新文件、运行缓存放在 K 盘。参考归档和原安装只读。十个缺失的 X 盘登记项保留。

- A81 [本机 Forge 对照](docs/sage-stores.md)覆盖 1024²、12 步 DPM++ 2M，16 对 RGB 和随机数流全等。热中位数比值 0.96187，原生整卡采样峰值较高。A82 两种尺寸共 130 张量与 A70、A70b 相同，PNG 与 A55 相同。候选性能尚待复测。
- A84 的 Precise 12 步 Euler 首次不同在第 4 步。A85 修正后通过解压检查，但混合 Euler 20 步出现第 9 步偏差。A87 将两种独立网格分开，见[开发包记录](docs/release-a87.md)。不可将 A84 或 A85 用作发版依据。
- A83 `709b9f7` 已在固定 16 个投影上核对全部 W8A8 输入、整数点积及 BF16 输出。A86 以 `2ecbbc0` 为集成起点。首次整网 DPM++ 2M 12 步与 Euler A 28 步分别通过 67、83 节点。A86-d 共享 target 链接了主线的稠密 CUDA 实现，三条均在生成前被拒。保留 `artifacts/a86-d`。重建的 `a86-e.exe`、`inputs-e.exe`、`probe86-e.exe` 在独立 target 生成。尚未启用默认 W8A8。
- 本次队列在根目录的 `artifacts/a81` 下。先查 `Get-Content "$r/run87.log" -Tail 8`、`Get-Content "$r/qa86.log" -Tail 8` 和进程。16:51 时 `run87.py` 的 PID 为 28744，父进程 40356。后继 PowerShell 32872 等待其退出后自动执行 `qa86.ps1`。不得重复启动。A87 旧清单额外核对用 `& $py -I -B tools/release_matrix.py $r --build 87`，全部九组完成后再判断。

## 2027-01-02 A81 接续与反向进程测量

接手时主线 `e2bfac5` 干净，origin/main 相同，无 stash。K 盘 artifacts 为空。X:/AnimaRust-build 的十个登记工作树目录已缺失，各索引无暂存差异，工作目录中原来的未暂存内容无法核实。未执行 prune 或 reset。只读参考根 `E:/AnimaRust-artifacts/2027-01-01`。本轮文件限于 K 盘，使用 `$r="$PWD/artifacts/a81"`，`$env:CARGO_HOME="$r/cargo"`、`$env:CARGO_TARGET_DIR="$PWD/target"`、`$env:TEMP=$env:TMP=$env:TMPDIR="$PWD/target/tmp"`、`$env:CUDA_CACHE_PATH="$r/cuda-cache"`、`$env:ANIMA_EMBED_PTX='1'`。

- A69 是旧发行冻结点，A70c 由 `582c189` 合入，A71 由 `116170f` 合入。A72 文本驱逐、A73 预分块、A74 减写、A75 门控融合、A76 网格、A77/A78 W8A8 均无可直接接续的独立提交。A73 曾记录完整补偿通过。归档有 A79 二进制，未找到对应源码提交或 A80 的整网证据。勿将旧 EXE 视作主线。
- 主线至 `aecc18c` 增加 INT8 描述检查、发布清单与配对工具。真实 40 块共 640 组权重检查通过。Vulkan-only `vulkan.exe` [反向实测](docs/vulkan-epilogues.md)完成两组 32 对 RGB，768²、1024² 热中位请求分别减少 4.44%、9.07%，VAE 变慢。关闭组未复现旧 17 秒热图异常。
- `experiment/a81-sage-stores` 的 `0a8408e` 为独立 CUDA 减写实验，基线 `base.exe`，候选 `candidate.exe`。fmt、Clippy、79 项常规 Rust 和 177 项 Python 测试通过。CUDA 库 15 项实卡测试通过，重采的固定 62+6 组共 612 项通过。GPU 队列脚本及运行状态见 `artifacts/a81/series.py` 和 `series.log`。已运行的目录不能重用，先看进程与各组 report.json。
- K 盘独立工作树 `.local/vk-a82` 的 `b2b420f` 仅改 point 与 packed_point 网格。新增跨行实卡测试通过，首次全组 9/10，大图融合测试未传开关。保留 `vk-ops.log`，用 `ANIMA_VK_LARGE_EPILOGUES=1` 复验。未合入。
- 独立 INT8 Forge 默认 BF16、Sage、双支首块采集 `artifacts/a81/int8`，67 节点、81 份块张量、8 份 Sage 输入输出，RGB SHA256 为 `03ac308d8c78a5a111a3350d340fe23d17900a866a7860df128df9d466559f5e`。开发回放第一次因 Torch 整数矩阵行数需大于 16 中止，保留 `replay-int8.log`。W8A8 尚未接入整网。

## 2027-01-01 A71 与 A70c 双端实测

主线 `116170f` 已合入大图八通道量化。4 组 220 项与 Forge 默认 BF16 参考全等，225 个文件与 A68s 完全相同。两组第二张的 V 量化 CUDA Event 合计分别从 101.48、183.00 降到 18.39、36.54 ms。参考采集、合计时间与限制见[设备计时](docs/performance-optimization.md)。A69 开发包为旧冻结点。

Vulkan 融合修订在 `experiment/a70-vk-large` 的 `f1260d8`，修复计划兼容与图像计数生命周期。A70c 的 110 个节点达标，130 份原生张量与两张 PNG 同 A70b。时间戳记录见[实测](docs/vulkan-epilogues.md)。继续保留 A70b 关闭组异常。A73 独立工作树的 20 个固定样例与 `legacy-long-a73-{0,1}` 真实轨迹均通过，仍依赖完整补偿。A74、A75、A76、A78 已编译，尚需整网、实卡和性能结果区分保留与淘汰。A77 读旧正支 15 投影，双支待独立采集。

## 2027-01-01 A69 完整回归及后续隔离实验

更新时主线 `7f38599`，解压程序来自冻结的 `e17f181`。[A69](docs/release-a69.md)三种 Windows 程序、源码 ZIP 复核通过。8 次隔离出图、65 条自由采样、3823 个节点通过，884 步 latent 全等。新增 `tools/release_matrix.py` 以 A62 历史矩阵和 A68s 大图的 4243 个张量、65 张 PNG 和 9 份指标 CSV 为基线，全清单文件一致。原始报告 `artifacts/mp/nvme/audit-zip69-inventory.json`，未发布稳定版本。主线格式、Clippy、72 个常规 Rust 测试和 169 个 Python 开发工具测试已通过。

SM89 A71 大图 V 内核逐位实测 `zero-vector-v-a71.log` 两项通过。固定 6 组 54 项通过，4 种大图Forge 捕获输入的首个自注意力和交叉注意力共 435748864 个元素全部相同。完整自由采样和计时另验。A75 在 `X:/AnimaRust-build/sage-a75`，首次编译出现借用移动错误，重新借用后修复。A76 在 `vk-a76` 测混合路径的工作组数量。A77 在 `int8-a77` 验证旧正支量化次序，A78 在 `int8-a78` 测双分支原生 INT8 真实投影。保持这些分支的独立性，各自提交前实跑。

## 2027-01-01 A69 包与 A70b 大图复验

主线 `2b918d3`，A69 冻结提交 `e17f181`。Windows 的三个二进制包和源码、8 项隔离实跑及解压目录校验已通过。Precise 双求解器含长提示 20 条 1084 项通过，224 步 latent 与独立参考全等。解压包另与 A62 对过 1284 份张量、20 份 PNG 和两份指标 CSV 的 SHA256。其余组完成后汇总，不能把 Precise 算作 Auto。

- `53fb12d` 归档 768² 和 1024² 共 32 对请求，见[配对实测](docs/paired-performance.md)。A68s CUDA 热运行慢 0.76% 和 3.86%。A69 采集标号的 CUDA Event 使用相同 A68s 程序，第二张图的 V 量化耗时 101.48 和 183.00 ms。
- `2b918d3` 增加 Vulkan 配对工具。[A70b](docs/vulkan-epilogues.md)的 64 张图已逐对校验，768² 热中位耗时降低 5.80%。1024² 关闭组在第三个进程中出现持续减速。尚不能将 55.3% 的实测差值全部归因于融合。
- 检查点 `checkpoint/a71-before-wide-v`、`checkpoint/a72-sage-memory`、`checkpoint/a73-vk-legacy` 和 `checkpoint/a74-before-sage-stores`。隔离工作树位于 X:/AnimaRust-build，依次为 vk-a70、mem-a72、vk-a73、sage-a74。A71 由主工作树构建，A74 叠加 A71。新驱动 JIT、缓存回收、预拆分 K/V 和减写实验均须另验，不在 A69 压缩包中。

## 2027-01-01 A66–A70

更新时主线 HEAD `16fb563`，A69 Windows 开发包的冻结目标 `e17f181`。新部署只使用 `artifacts/mp/packages-a69` 的新目录，工作树已切至 X 构建盘。不能复用 A62 的发行验证结果。

- `cf206f9` 逐条回放 Wan 卷积，`6ffd398` 修复 C64 遍历、矩形双归约重叠行和尾块。A68s 在两个矩形各 105 次卷积完全一致，独立解码三种非 1024 尺寸共 351 项和 36 行额外数据全部相同。A64、A66、A68p、A68r 的偏差分别保留。原始文件索引见 [Wan](docs/sage-vae.md)。
- `e17f181` 扩展 28 层无 LoRA 的大尺寸 DPM++ 2M Normal Auto。显式 A64、自适应 A68r、自适应 A68s 对四个 Forge 独立参考分别为 214、216、220 项全等，均为 220 项达标。见[逐轮汇总](docs/benchmark/sage-large-a68.csv)。`artifacts/mp/hw-a69.log` 38 项真实硬件测试通过，`a69pre` 的工作区格式、Clippy、71 项常规测试与 155 项 Python 测试通过。三种 Windows 功能组合 Clippy、x86_64 和 aarch64 Linux 全工作区交叉检查通过，Linux 仍未实机执行。
- `08e2cb1` 归档 A62 的 48 对实测。A67 的 cuBLASLt 变体仅在分支 `experiment/a67-sm89-tile19`，提交 `2e183a6`。实测 1024² 全图慢 1.96%，没有进入主线。初次数据核验误用了连续生成的 PNG 文件名，`ce2dfd5` 修复并单独复审全部原始文件。详见[计时和归约](docs/performance-optimization.md)。
- 大图计时用 `16fb563` 的 `--paired-requests --paired-large --memory high --attention auto`，输出到 `artifacts/mp/nvme/sage-requests-a68s-宽x高`。首组 768² 全部 16 对原始 RGB 和随机流一致，热图 1772.468 对 1759.071 ms，原生 VAE 慢 20.015 ms，整卡峰值高 1658 MiB。不可把 512² 的优势推广到其他尺寸。
- A70 单独工作树 `X:/AnimaRust-build/vk-a70`。只设外层环境变量会被 `mixed_matrix.py` 隔离。第一轮 `highres-a70-vk` 是关闭新融合的真实基线。A70b 对照必须向子进程显式传入开关，同时检查 stderr 与每图 JSON 调度次数。两种方图均记录 round128 2016 次与 gelu128 336 次。实卡计时、合入与否及发布验证分开记录。

## 2027-01-01 A63–A65

更新时 HEAD `485ad0b`，检查点 `checkpoint/a63-sage-mean` 和 `checkpoint/a64-geometry`。A62 验收报告 `ec30be7`。K 均值修复 `716aeb9` 令 6 组长度 2304、3952、4096 的固定输入 54 项全等，另验历史 62 组 558 项全等。保留 `artifacts/mp/large/sage-large-a63/check-a62` 的 2215 个差异。A64 接入四种实际图像几何，保留 512² 接口和 Auto 选择边界。显式 Sage 实卡[数值结果](docs/sage-validation.md)共 220 项达标，214 项逐字节相同。四份 Forge 参考 `artifacts/mp/large/bf16-{宽}x{高}-01` 使用 `--dispatch --sage --block-inputs`。实卡 `ut-cache-a64.log`、`ut-cuda-a64.log` 通过。A65 静态 PTX 资源记录见 [优化文档](docs/performance-optimization.md)。工作区 fmt、Clippy、Rust 68 项和 Python 145 项通过。

接续时区分 `artifacts/mp/large` 指向的 E 盘和 `artifacts/mp/nvme` 指向的 X 盘。K 盘只有约 0.88 GiB 可用，避免在其写入大文件，设置 `$env:CARGO_TARGET_DIR="X:/AnimaRust-build/20270101"`。新的整网、Lt 和固定 VAE 结果须分别记录。除 1024² 外，另外三组的 VAE 和 RGB 尚有误差。先查各层卷积输入和分条，保留原始记录。A62 开发包无这些新功能，后续需重新封包。

## 2027-01-01 A62

冻结代码 `df51122`，检查点 `checkpoint/a62-release`，在 `artifacts/mp/packages-a62` 生成 Windows 三包、源码包和 SHA256SUMS。8 次隔离出图、61 条解压包自由采样、3603 个节点均达标，836 步 latent 全等。硬件 35 项通过，Linux 仅交叉检查。详见 [A62](docs/release-a62.md)。A62 后提交 `6cbd97f` 允许 28/40 层与三个采样器的逐请求复验。新形状、内核和计时均在 A62 之后独立测试。保留全部 A62 原始记录。下轮仍须重打包复验，不能据此创建稳定标签。

## 2027-01-01 A58–A61

更新前 HEAD `3fe041b`。配对计时 `15412e0` 与报告 `6f38019` 已提交。Vulkan 只在实测设备 10de:2702 默认融合混合 2048³ 投影写回 `5b3723a`。反序配对各 20 张从 1496.399 到 1453.951 ms，四条 A58 默认轨迹的 232 项与 A57 显式组合完全相同。`869eec0` 核验 28/40 层的完整 LoRA 参考。动态合并回退内存修复 `fcacbcd`。A61 秩 8 合并修正 `3fe041b`，原失败为两个后端 step11/12，修正后两组各 55 项达标，详见 [文本 LoRA](docs/text-lora.md)。A61 的真实合并、失败保留、卸载和回退测试通过 `artifacts/mp/test-sage-merge-a61.log`。主工作区 fmt、Clippy、test 和 Python 133 项通过。独立文本工具另行构建并运行。

旧版 Vulkan 快速路径的长提示在 12 组配置中仅全开六项时两个求解器同时通过，首差和失败见[分项复验](docs/vulkan.md)，没有把补偿实现宣传为吞吐优化。准备 A62 候选开发包，仍需运行独立包实卡验证。未验证平台、真 FP8 与量化内核、完整分辨率步数组合、低显存、图捕获等保留在发布范围。不要将开发包标记为稳定版。

## 2027-01-01 A56–A57

更新前 Git HEAD `1434ca6`。检查点 `checkpoint/a56-before-sage-lora` 保留引入离线合并之前的实现。A54 独立 Vulkan 写回舍入 `a368f1c`。2.9B 独立基准 `b83c880`，热图 1068.492 对 1200.465 ms，VAE 和显存仍落后。四种较大尺寸显式 FP16 的 440 个节点全部达标，96 步 latent 逐字节一致 `7428c11`。A57 双行调制和舍入组合的四组 Vulkan 轨迹 `artifacts/mp/large/vkround-a57` 与 A54 的 metrics.csv 逐字节相同。

`1434ca6` 新增 SM89 BF16 的 28/40 层稠密 DiT 离线合并，四份真实独立参考、固定算子、244 个自由采样节点均一致，见 [LoRA 测量](docs/forge-precision.md)。Auto 与显式 Sage 都通过 A/B/A、失败保留、卸载、CFG 切换和显存回收检查，见 `artifacts/mp/test-sage-merge-a57.log`。主机内存额外占用按投影总量计算，不能与跟踪的 GPU 常驻相混。

A57 首次逐请求配对 `artifacts/mp/large/sage-requests-01`，标准 512² DPM++ 2M 12 步，三次冷启动、三次预热和十次热图共 16 对 RGB 均逐字节一致。两端冷图 0 命中、预热和热图 2 命中。请求到 CPU RGB 的热中位耗时 Forge 864.825 ms，CUDA 752.400 ms。内部管理与插桩不同，保留 strict_comparison=false。下一步复验加入双行调制后的 Vulkan BAAB，核对增强验证器，再重建 28/40 层独立包。模型、权重、图片、编译缓存和历史失败数据均保留在 Git 外。

## 2027-01-01 A51–A55

更新前 HEAD `109f637`，A50 归档保持原状。CUDA BF16/Sage 的 40 层循环在 `9e5df00`，自动选择在 `684b8c4`，解压包验收入口在 `89508e3`。2.9B preview v1 与 Silvermoon 各有 DPM++ 12、Euler 20、Euler A 28 步三组，450 个节点和 120 步 latent 全部逐字节一致。标准模型交叉回归 165/165。证据在 `artifacts/mp/large/sage-matrix-a53-{28,40}`。

Vulkan 双行调制 `cc3ebbd` 固定输入 12,800 个输出位相同。第一轮一对变慢，反序复测两对有收益，合并各 40 张热图中位数 1553.820 → 1534.238 ms。`17fbd37` 仅在 10de:2702 默认启用。A54 的 round128 把独立 FP16 舍入移入协作矩阵写回，固定输入 4,194,304 项相同，含长提示的四条轨迹 232 项达标，逐项指标与 A50 相同。两项实验各自保留所有原始记录，组合需单独验证。CUDA 同流共享 Lt 工作区 `109f637` 节省 32 MiB，299/299 字节一致，四轮中位数约 754–757 ms，没有稳定加速。

继续按独占 GPU 顺序做 2.9B 对照、四种大分辨率显式 FP16 对照、Vulkan 两项组合复测和三种开发包复验。下一阶段验证 BF16 离线 LoRA，不能把 FP16 参考混入 Sage 结果。仍需补齐异构实机、量化、低显存与完整矩阵等 ROADMAP 验收，未发布稳定版。

## 2027-01-01 A50 Windows 开发包

检查点 `checkpoint/a50-release` 对应 `edee27e`。融合 MLP 投影和 GELU 的 Vulkan 内核 `b651c2a` 仅在实测设备与形状上默认启用。共享权重映射和按请求复用编码、解码精度的修复在 `c13c2e0`。构建和验证结果见 [A50 归档](docs/release-a50.md)。首次长提示启动命令把选项拆成字符，未进入测试。原始错误在 `artifacts/mp/precise-a50-long.log`，修正命令后全部四组通过，见 `precise-a50-long-r2.log`。三套自由采样共 2,799 项达标，644 步 latent 逐字节一致。旧版 Vulkan 快速与精确参考的偏差仍单列，不合并计算。

`fa9fb8b` 增加按实际权重核对 28 和 40 层的参考预检。A51 先测显式 Sage，A52 实验 Vulkan M=2 调制，仅在完成独立实测后再决定默认策略。使用 E 盘的 `artifacts/mp/large` 存储解压版、原始轨迹和固定输入。K 盘可用空间不足 2 GiB，后续 debug 构建使用 X 盘。

## 2027-01-01 A48 基准与 A49 原位写回

写入本节时 HEAD 为 `47ad6f6`，回退点 `checkpoint/pre-sage-inplace`。A48 [四轮基准](docs/sage-performance.md)在 `artifacts/mp/large/sage-bench-04` 至 `07`，首图的十二对 RGB 一致，热图未逐张保存。DPM++ 2M 复测 20 张，Forge / CUDA 的中位耗时为 864.071 / 789.145 ms，整卡峰值为 6920 / 7933 MiB。计时边界、缓存和显存管理仍有差别。A49 固定输入 97 项、62 个算子形状和三条自由采样轨迹通过。[原位写回](docs/performance-optimization.md)的交错计时分别节省 25.43 和 30.66 ms。格式、Clippy、工作区测试和 116 个 Python 开发工具测试通过。

正在按顺序验证 Vulkan 融合及引擎切换，再打包复验双精度参考。仍须分开处理不同型号和不同精度的验收。

## 2027-01-01 A47 / A48，默认 Auto 的真实 BF16/Sage

代码检查点 `babe475`，此前 `3cef395` 修复解码归约，`7ffe51a` 增加重叠条带校验。原始基线、A39–45 失败和新的固定输入逐位成功结果均保留。`docs/sage-vae.md` 汇总 88 项实时和 29 项独立归一化回放。A46 三组 165 个自由采样节点和 16 对解码后 PNG 完全一致。A47 默认 Auto 扩展到九组 512²，567 项全部逐字节一致，包括 180 步 latent。见 [逐层结果](docs/numerical-validation.md)。实际入口 `Engine::prepare_precision`，显式 `--attention fp16` 锁定旧对照，`--attention sage` 强制满足条件。自动切换后清理文本权重与条件缓存。实测 17 次同引擎恢复及与显式模式逐字节对照通过。

独立 CUDA Event、跨步 K/V 和 Lt 结果见 [性能报告](docs/performance-optimization.md)、[Lt 对照](docs/sage-lt.md)。`checkpoint/sage-lt-experiment` 保留复用计划的开关实验，正式只省去完整覆盖时的输出清零。`95dab28` 交叉 K/V 按请求保存，多约 113 MiB，省去 11/12 的交叉 K/V 投影和量化。`262d833` 禁止 VAE split-K。`d361ca8` 首卷积隐式 MMA，`382f88f` 实现分块 SDPA 重标，`81b05f2` 为 RGB 输出头和通道分组。早期显式 Sage 参考不能代替默认 Auto 验收。

下一步继续复测双端包、扩展其他硬件和模型，保留当前逐字节基线。SM75、跨厂商 BF16、Linux 运行、完整 CUDA Graph、多分辨率与量化原生计算等仍在首版范围。

## 2027-01-01 A35 至 A36，显式 SM89 Sage

从 `checkpoint/pre-sage-runtime` 进入 CLI 集成。关键提交为 `ebf553a`（K 均值归约修复）、`73cede7`（原生整网）、`8b011ea`（零 V 修复）、`2756884`（基准计划校验）。原始失败与独立参考见 [Sage 自由采样](docs/sage-validation.md)。A35 三组 CLI 及 16 对 PNG 均通过，A36 继续通过 62 组固定输入，见[数值报告](docs/numerical-validation.md)。旧版 CLI 记录的显存描述有误，实际已包含两份 Lt 工作区，漏算瞬时分配，`442a0f3` 已修正文字。现有 A33 包不含该选项。无参 Auto 仍对应显式 FP16，待扩展 SM89 覆盖。

后续应分别复验 A36 后的计时、双端 Precise 与 FP16 矩阵，优先分析 Sage DiT、交叉投影、Lt 计划及 VAE。大型实验使用 `artifacts/mp/large`，该目录在本机指向 E 盘。K 盘空间有限，增量 Cargo 测试使用 `X:/AnimaRust-build/20270101`。未移动历史记录。

## 2027-01-01 A33 独立包与 Sage 长度复验

[A33 的四份归档](docs/release-a33.md)对应 867b558。四组受限 PATH 的 Precise 和双端包 20 组 Auto 复验全过，240 个 Auto 步均逐字节一致。29 个实卡测试全过，日志 artifacts/mp/hw-a33.log。Euler 和 Euler A 的额外冷热数据见[基准](docs/precision-benchmark.md)，未作严格同精度声明。固定输入探针 19034cc，检查点 checkpoint/pre-sage-shapes。保留 K=1008 两组均值错误与修复结果。artifacts/mp/sage-check-01 复跑 62 组、558 项零差异。工作区格式、clippy、CPU 测试、示例 2 项测试和开发工具 74 项通过。K 盘空间有限，新建的大型实验置于 artifacts/mp/large，联接至 E 盘。下一步用原始 BF16 权重验证首块投影、归一化及实际注意力链路。

## 2027-01-01 A33 与 Sage 首块优化

提交 `02bf7ac`。复验使用 `cargo run --release -p anima-cuda --example check_sage -- artifacts/mp-forge/sage-sm89-01/diag/sage --compare`。原始数据 `artifacts/mp/sage13{,b}.log`、`sage-bench-02/report.json` 和[性能文档](docs/performance-optimization.md)。首块两条量化加注意力路径分别为 123.90 与 79.87 µs。只覆盖固定 HND、SM89、batch 2，不能代表整网。cuBLASLt 缓存两种顺序实测均未证实端到端收益，保留 `ANIMA_CUDA_LT_PLAN=1` 实验，默认关闭。A33 程序 `artifacts/mp/v33.exe`，基准另见 `artifacts/mp-sweep-a33`。工作区 fmt/clippy/test 和 58 个开发工具测试通过。

## 2027-01-01 A32 复验与 SM89 SageAttention

提交 `b9115b8`，检查点 `checkpoint/pre-sage-opt`。A32 复验实际 28 项 GPU 测试、20 组 Precise（224 步零差异）和 [20 组 Auto](docs/benchmark/mp-matrix-v32-all.csv)（1148 项全过，1108 项全等，240 步零差异）。先前两轮 Precise 的 CSV 与历史基线同字节。A32 三后端归档仍待重新打包。有效测试二进制 `artifacts/mp/v32.exe`。

新增任务优先实施稳定 Rust 的 SM89 SageAttention2 与 cuBLASLt 计划缓存。真实缺省采集 `artifacts/mp-forge/sage-sm89-01`，旧 default 的 55 项全等。首块 QK/V 量化在 `sage3.log` 全等，自注意力与交叉注意力本体 `sage5.log` 仍差 310 个值，`sage7.log` 两组输出全等。复现和限制见 [Forge 精度](docs/forge-precision.md)。PTX 8.7 仅用于 SM89 独立开发探针。工作区格式、clippy、45 项 CPU 测试和 58 项 Python 测试通过。后续需单独验证每层、其他形状、BF16 源权重与端到端。不得启用未验证的默认路径。

## 2027-01-01 混合精度 A31

提交 `8eac377`。A24、A25 保留两次长提示失败。A26 至 A32 的 40 层回放从 61 处差异降至 0，A28 出现非有限值，禁止采用无符号指数。完整数据见[长提示矩阵](docs/mixed-matrix.md)。A31 自由采样 CUDA 和 Vulkan 共四组全过，48 步 latent 全等。A31 格式、clippy 和工作区测试通过。CPU RNG 零符号修复在 `6128031`，已同步构建 benchmark_inputs。所有失败记录仍在，原始大文件自 A24 起使用 `artifacts/mp/large`。下一步继续硬件、Precise 和归档复验，优先采集中间量并实现本机 SM89 BF16/SageAttention2，实测 cuBLASLt 计划缓存。A20 包不含本次改动。

## 2027-01-01 混合精度 A23

提交 `2b1488b`。A20 包已验证，见[清单与校验](docs/release-a20.md)。原有精确模式基线未改。A21 至 A23 的 [Shift 3 长提示](docs/mixed-matrix.md) 引入独立 Forge 参考，修正 CUDA M=768 的投影归约与长 Qwen GQA。A23 双端 4 个文本实卡测试和两个混合测试通过。格式、clippy 与工作区测试通过。CUDA 110/110 个节点通过，106 个同字节。Vulkan 两组仍超限，首层 Qwen 注意力差两个值，适配器自注意力和末层投影待修复。详见 `artifacts/mp/x23-vulkan` 与 `artifacts/mp-matrix-v23`。A23 初版语法错误记录于 `text-a23.log`，修正后见 `text-a23b.log`。

K 盘不足 9 GiB，新大文件保存在已忽略的 `artifacts/mp/large`，本机联接到 `E:/AnimaRust-artifacts/2027-01-01`。不覆盖先前实验。当前仍为开发版，默认 BF16/SageAttention、量化原生路径、跨硬件与发布矩阵待验。

## 2027-01-01 混合精度 A20

写入本节前 HEAD 为 `f450b1f`，A19 的 Windows 包对应 `b4cf56f`。之前的[开发快照校验结果](docs/release-a19.md)和 `artifacts/mp/packages-a19` 保留。A19 双端与单端共 4 次隔离 Precise 真实出图全部通过，同后端 PNG 一致。完整 26 项显式硬件测试通过。实际 48 张 PNG 在 32 对 RGB 比较中全部通过。CUDA-only、Vulkan-only、双端 clippy 和 Linux 两种目标 check 均通过。

A20 的独立句柄和原地 GELU 只改变混合投影。工作区三项检查和双端 mixed 测试通过。合批与串行 CUDA 自由采样各 53/55 逐字节一致。十张热图的开关实验和设备事件见[性能记录](docs/performance-optimization.md)。历史 `p20.log` 记录漏计 cuBLASLt 的分析失败，`p20b` 在原始记录上重算。接续时须使用新的 artifact 路径。

三方 3/3/10 冷热重测保存为 `artifacts/mp-bench-v20`。热中位显式 Forge 0.878、CUDA 1.063、Vulkan 1.561 秒。六对首图 RGB 通过，CPU 独立随机流和网格检查通过。完整基准矩阵有 45 种组合，`artifacts/mp/sweep-plan-a20` 仅为计划。剩余尺寸和配置仍需单独执行。开发工具单测共 46 项通过。

## 2027-01-01 混合精度 A19

本节写入前 HEAD 为 `1f0aa8a`，该提交与 `artifacts/mp/v19.exe` 的原生代码一致。本轮检查点还包括 `checkpoint/pre-gemm128`、`checkpoint/pre-compact-mlp`。所有失败目录和历史参考继续保存，后续运行需新建目录。

- A16 的 40 块预览和社区版各端 65/67 项全等，其余通过。双 LoRA 两端超限，原因是 BF16 的非零低幅值提前转 FP16。A18 改为按源精度读取，双端各 53/55 项逐位一致，其余通过。见[兼容性](docs/compatibility.md)。
- A16 短形状探针覆盖 8192 个矩阵，偏置位置经第二组签名校正。A17 的 128×128 分块在普通和打包输入上均通过且 65 份完整生成转储与 A15 同字节，Vulkan MLP 设备时间由 618 降至 490 ms。见[性能实验](docs/performance-optimization.md)。更换着色器期间 `test-a16b.log` 有一次 rustdoc 缺少新生成的 SPIR-V，A17 与 A19 整个工作区重建通过。A19 格式、clippy、测试与 45 项开发工具单测通过。
- A19 独立 3/3/10 重测，热中位 Forge 0.877、CUDA 1.100、Vulkan 1.585 秒。详见 `artifacts/mp-bench-v19`，逐进程主机和 GPU 采样单列。
- 仍需区分 Forge 缺省 BF16/SageAttention 与当前显式 FP16。不要用单组结果代表其余尺寸、低显存或厂商。继续检查 A19 的三方完整基准和全图独立采集、验证发布工具，再继续 CUDA 投影优化。

## 2027-01-01 混合精度 A15

写入本节前 HEAD 为 `83a689e`。保留 `checkpoint/pre-mixed-lora`，A12 及更早的记录在下方。新增 `artifacts/mp-matrix-v13` 和 `v14` 的独立流。A14 双端 10 组、550 节点全通过，530 项全等，含全部 120 个 latent。A15 完成 VAE 融合，独立解码 54.40 / 75.11 ms。双端核心单图另在 `artifacts/mp-matrix-v15` 全部通过。Vulkan 尾矩阵测试底层 Windows 软件乘加与硬件 FMA 有差异，保留失败的 `text-a14.log`。改用 FP64 计算乘积并逐项舍入 FP32 后 `text-a15.log` 通过，未放宽逐位断言。A15 工作区格式、clippy、测试、双端 mixed 通过。40 项开发工具测试通过。

A12 重新启动三方，热中位 0.886 / 1.105 / 1.867 秒，详见[性能与适用范围](docs/performance-optimization.md)。当前应继续扩展模型、LoRA 和尺寸，复查显存、MLP、VAE，打包后用解压出的程序检查完整轨迹。依旧为 0.1.0-dev。

## 2027-01-01 混合精度 A12

写入本节前 HEAD 为 `518bbd6`。A6 到 A12 的主线为双端分块 KV、混合 SDPA 归约、Qwen 旋转、带偏置的精确 FP32 投影和混合 MLP 不分段累加。详见[内核与性能](docs/performance-optimization.md)、[Forge 实测](docs/forge-precision.md)和[全部独立轨迹](docs/mixed-matrix.md)。

- `artifacts/mp/precise-a9-{standard,long}` 再次通过 20 组、224 步精确回归，CSV 与历史同哈希。A12 格式、工作区 clippy 和单测通过，另运行了双端混合算子测试。此前 A7 全硬件测试通过，A10 完成独立后端和 Linux 两种目标检查。Linux 运行、SM75 和非 NVIDIA GPU 尚未复验。
- `artifacts/mp-matrix-v{5,8,9,12}` 保留所有阶段的真实图片和失败。A12 标准版 CUDA 无 LoRA 的四条轨迹逐步全等，Vulkan 两种 Euler 通过。Vulkan 两种 CFG 的 DPM++ 2M 与双端单 LoRA 仍在第 11、12 步超限。下一步分别对照 Vulkan 文本分段和 LoRA 增量舍入。本机默认 BF16/SageAttention 仍未覆盖。
- A8 独立 3 次冷启动、3 次预热、10 张热图，Forge 显式 FP16、CUDA、Vulkan 的热推理中位数为 1.001、1.106、1.891 秒。该阶段仍有超限，不作为同精度结论。新测量均用新目录。

## 2027-01-01 混合精度接续

本轮起点 `24236c4`，保留本地分支 `checkpoint/pre-mixed-24236c4`。写入本节时 HEAD 为 `c62b80e`。工作目录 `artifacts/mp`，A1 至 A5 均保留，v5.exe 对应本阶段双端实现。仍是 0.1.0-dev。下一轮复验须另建目录。

- 原 `tools/fp16-flow.json` 的 SHA256 为 `CFAD80791D24B260402DB8B6ABE5428D023C73B5AA5563DD8D1771CAC3F329EE`。Precise 首次改造后的 `artifacts/mp/precise-a2-{standard,long}` 双端逐步回归通过，20 组、224 个 latent，metrics.csv 与 round2/verified 对应文件同哈希。
- `artifacts/mp-forge` 保留九组 Forge 真机轨迹及失败尝试。缺省 SM89 是 BF16 配合 SageAttention，当前 Auto 复现显式 FP16/PyTorch 对照配置。细节见 [实测映射](docs/forge-precision.md)。`artifacts/mp-vae` 同末步输入的两个解码器均通过原阈值。
- `artifacts/mp-bench-batched` 使用 v4 记录，512² DPM++ 2M 合批 CFG 的热运行中位数为 Forge 1.001、CUDA 1.198、Vulkan 2.673 秒。不能据此宣称同精度达标。A4 两端末步相对 RMSE 0.03200 / 0.03063。A5 混合 RMS 归约修正后，CUDA 首层旋转全等，末步降至 0.02334，Vulkan 0.02916，仍超限。Vulkan 交叉注意力在设备时间戳中从 211.5 降到 60.6 ms。原始计时在 `artifacts/mp/p4`、`p5`。
- `artifacts/mp-matrix-v5` 执行独立自由采样矩阵。后续优先核对 SDPA 分母顺序、VAE 和条件精度，再复测自注意力、MLP 及完整图。矩阵、包装、真机和跨平台状态须以下次复验为准。历史发布和失败记录保留如下。

## 第二轮追加验收与最终交付

当前交付目录为 `artifacts/round2/verified/packages`，之前的 `artifacts/round2/packages` 保留作开发快照。更新记录前 HEAD 为 `27a134b`，引擎最后改动为 `ca41580`。本次 0.1.0-dev 归档的 HEAD 见 Git bundle 或源码 ZIP 的 comment。下文旧版本号、路径、校验值和样本数保留作历史记录。

- `af904de` 扩展长提示测试。原默认路径只有 CUDA Euler A 通过。CUDA 在 `a5b62f8` 修正长序列 GQA，Vulkan 在 `f0a2f6c` 增加因果和适配器路径后仍有偏差。进一步检查第一个词元，它的因果 softmax 只有一个键，偏差可从投影开始追查。`aa5e473` 的分段探针覆盖 8,184 种形状，`3f05de7` 与 `ca41580` 对齐精确模式的投影分段。687 个 Qwen 词元、781 个 T5 词元的加权长提示通过。
- 本次打包的双后端程序 SHA256 为 `6E9DC99057700396B36D6496CD3B6204480CB38D5AC7358D7B15666F229F7ECE`。相同 SHA256 的程序未设置 Vulkan 模式开关，使用 `tools/solver_matrix.py --exact-steps` 运行 16 组标准长度及 4 组长提示。与 [归档指标](docs/solver-matrix.md) 逐行对照，1,084 行一致。独立复核了 224 份 latent 与原始参考文件的 SHA256。最低图像 PSNR 54.787 dB，最低 SSIM 0.999662。VAE 及最终 RGB 有非零差异。
- 三个新 ZIP 均在受限 PATH 下解压运行，验证长提示 DPM++ 2M，四次通过。同后端的单独包和双端包生成相同的 PNG。图像与日志在 `artifacts/round2/verified/{standard,long,smoke}`，验收文件名为 `AnimaRust-validation.zip`。新旧性能表采用相同短提示的计算路径，计时版本和样本量见 [基准](docs/benchmark.md)。并行复验期间的耗时不作为性能基准。
- 通过 cargo fmt、全工作区和单端 clippy、31 个常规测试、21 个真实设备或权重测试、5 个 Python 诊断测试、Linux x86_64 与 aarch64 的 cargo check。原阈值和 CLI 校验器相对 `60e1b4a` 未改。
- 强制快速模式下长提示 DPM++ 2M 末步相对 RMSE 为 0.03447，PSNR 29.37 dB。仅对齐文本以及同时调整 DiT 投影分段均未让两种采样器同时达标，实验代码未合入。后续优先排查快速注意力的逐块误差，继续优化精确模式与 VAE。其他 GPU、超长提示、整合文件及干净系统验证仍按 [路线图](ROADMAP.md) 执行。

## 第二轮完成记录

本记录提交前 HEAD 为 `cfb14e5`。完整 Git 历史和源码归档以最终 HEAD 为准，工作区为 K:/oss/AnimaRust。版本仍为 0.1.0-dev。下面的阶段记录保留了开发途中的失败证据，本节为当前状态。

- `tools/fp16-flow.json` 和 CLI 校验器相对 `60e1b4a` 均未变化。已排除 CPU RNG、Normal 网格、分支调制、短 GQA、DiT 分组归约、注意力概率下溢和 DPM 标量算术引起的原始样例偏差。单纯提高主机数学函数精度无法对齐 CUDA 的逐操作舍入。
- [轨迹复验](docs/solver-matrix.md)共 16 组、864 个节点。CUDA 与 Vulkan 精确模式的 176 份去噪 latent 和原始参考逐字节一致。VAE 与 RGB 仍有非零误差。Vulkan 在 `4ced58f` 的 512² DPM 20 步案例第 6 步开始偏离，第 19 步误差 0.05270。`a006021` 修复分组缩放，`840103e` 优化零尾部与分块，`5cf264e` 使 CLI 在设备支持时自动选择精确模式。最后一次运行 `artifacts/round2/auto-vulkan` 的整份 CSV 与 `docs/solver-matrix/vulkan.csv` 哈希相同。
- CUDA 1024² Euler 28 步未注入噪声，44.550 dB / 0.997185。真实 PNG 为 `artifacts/round2/large/lake.png`。其余案例在 `artifacts/round2/solver-cuda` 和 `artifacts/round2/auto-vulkan`。原始参考在 `artifacts/solver-*/ref` 和 `artifacts/round2/more`，详细参数见各自 manifest。
- [22 组回归](docs/regression.md)与 [GGUF LoRA](docs/gguf-lora.md)、[文本 LoRA](docs/text-lora.md) 已完成，模板和脚本见 tools。实机 RTX 4080 SUPER，Intel UHD 770 验证通用 Vulkan 算子和拒绝不支持的强制精确模式。
- [计时、内存和对照说明](docs/benchmark.md)覆盖完整 Forge Neo、ComfyUI、CUDA、Vulkan 快速及精确模式。两端热运行尚慢于 Forge。开发机仅在项目内创建副本和输出，未修改原始安装。新版 256²、4 步连续生成各 100 张，每个设备分别有 100 份不同的解码像素，逐图结束时设备分配恒定。保留 `artifacts/round2/stress-*`。
- 通过 cargo fmt、workspace clippy（含所有目标、特性和独立后端）、30 个常规测试、20 个设备或本地权重测试、5 个 Python 诊断单测。x86_64 与 aarch64 两个 Linux 目标通过 cargo check。硬件日志见 `artifacts/round2/qa`。
- 三种 Windows ZIP 在 `artifacts/round2/packages`。构建码为 `5cf264e`，说明和性能表为 `e7ef8dc`，测试脚本为 `cfb14e5`。从 ZIP 解压并使用受限 PATH，四次 DPM++ 2M 验证均通过，单端与双端的同后端 PNG 哈希一致。双端 EXE SHA256 为 `3BC608BB2726F25223647EAF086643683EA83AF3F04C640FB7DA53ADC5D29D96`。运行时模块列表见 `artifacts/round2/smoke/*/modules.txt`。CUDA 加载驱动和 cuBLAS 12，Vulkan 未加载这些 DLL。未发现 NVRTC、Torch 或 Python 运行库。
- 继续按 [ROADMAP](ROADMAP.md) 推进。优先在保证精度的前提下降低 DiT 与 FP32 VAE 延迟，完善其他 FP8 缩放、真实三合一 SafeTensors 与长提示验收。CUDA Graph 实验只验证固定缓冲区的投影。Turing 22GB、AMD、不同显存档位独显、Linux 实机和干净系统安装均未验证，不创建稳定标签。

## 采样器与 GPU 接续检查点（历史）

- 提交 0fba718 和 4ced58f 完成 CUDA 补偿注意力、Vulkan 精确计算路径和两端 DPM++ 2M 标量修正。埋入 PTX 的 Windows 包由构建机 NVRTC 编译，运行时需要驱动与 cuBLAS。CLI 可显式选用 `--vulkan-precise`。
- RTX 4080 SUPER 上两个初始失败案例都已按原始限制通过。CUDA 的 8 个扩展测试中所有 latent 逐步一致，见 docs/solver-matrix/cuda.csv。Vulkan 384×256 原样例通过，正在复验其余 6 组。工具为 tools/solver_matrix.py，历史参考 artifacts/solver-*/ref 与 artifacts/round2/more，未注入噪声。
- 测量在 artifacts/round2/finalperf，CUDA 已完成三种采样器的独占计时。Forge 报告在 docs/benchmark/forge*.json。正在做量化和 LoRA 回归、Vulkan 性能与最终包复验。仍需保留硬件未测项。

## 第二轮检查点

- 接续时 HEAD 为 3952a39。原始阈值不动。e1b8493 和 59f7db8 修正 CPU 噪声、网格和更新次序。固定真实速度场后 Euler A 每步一致，DPM++ 2M 的 CUDA 末步相对 RMSE 约 2.44e-7。见 docs/solver-replay.md。
- CUDA 与 Vulkan 短提示 Qwen 对齐实验完成，Euler A 原失败样例通过，DPM++ 2M 自由运行仍超限。正在核查适配器与 DiT 的高精度 SDPA。实验在 artifacts/round2，参考条件不可替代原生计算。
- Forge 实机基准见 docs/forge-benchmark.md。接下来重跑双后端同参数、扩展种子和原始验收集、检查打包。稳定发布仍须满足 ROADMAP.md。

## 上轮检查点

- 本记录更新前的 Git HEAD 是 `644ea65`。引擎代码基线 `f05503a`，压缩 FP8 与 LoRA 验收 `81622e8`，社区微调 `aef2196`，文档 `c8ab207`，Windows 打包脚本 `969dcb2`。记录本身提交后的 HEAD 见 `git log -1`。工作目录 K:/oss/AnimaRust。版本为 0.1.0-dev，尚未创建稳定标签。
- 本机 Windows x86_64 GNU Rust 1.97，RTX 4080 SUPER 32760 MiB，CUDA 12.6，驱动 621.14，Intel UHD 770。Forge 位于 G:/sd-webui-forge-neo-aki-v1/sd-webui-forge-classic，保持只读。仅开发对照可用 G:/sd-webui-forge-neo-aki-v1/python/python.exe -B。正式运行不需要 Python。不要提交图片、权重与转储。
- 七个 Rust crate 共享完整网络。标准 28 层、2.9B 40 层、ConvRot INT8、缩放 FP8 E4M3FN、GGUF、原生双路 LoRA、Qwen3、T5 适配器、Wan 解码、四种采样器与 GPU 后端均已出图。精度及限制以 docs/compatibility.md 为准。

## 验收与复现

- `cargo fmt --all -- --check`、全特性 Clippy（-D warnings）、常规测试 25 项、release 实卡和权重测试 13 项通过。用 tools/test-hardware.ps1 重跑实卡组。早期传相对路径时 Cargo 在子 crate 目录找不到权重，已改为提前解析绝对路径并复验通过。Windows 双后端、CUDA-only、Vulkan-only 构建均通过。Linux x86_64 和 aarch64 均通过 cargo check，未在 Linux 真机执行。
- artifacts/reference{,29,8}{,_lora} 保存六份 Python 参考和 manifest，运行 tools/matrix.ps1 可重建双端报告。512² Euler 12 步的 12 组 756 个节点通过，详见 docs/final。artifacts/Alpine-Express.png 为独立生成噪声的 CUDA 1024²、28 步、CFG 4.5、seed 114514 验收图。对照 PSNR 40.938 dB，SSIM 0.994389。
- 最终双后端 exe 的 SHA256 为 `B144E5816F3CD3851F9F0B13D83EF529DBD2F06B002B6398DA4D6FB5C49A46D7`。artifacts/regression 包含原 12 组、标准 FP8 开关 LoRA 4 组、独立 GGUF 2 组、三合一 GGUF 加 LoRA 2 组、silvermoonmix 2.9B 2 组和 1024² CUDA 1 组。共 23 组 Euler、1393 个节点全部通过。运行 `python -B tools/check_reports.py artifacts/regression` 实测两套指标实现最大差 1.596445e-12。图像误差见 docs/compatibility.md。另两种采样器失败见下文。
- CUDA、Vulkan 分别连续生成 100 张不同像素的 256²、4 步 PNG，结束时跟踪分配稳定在 4818.31 与 5330.19 MiB。真实多 LoRA 热切换、零权重、反复卸载、流式加载及基准见 docs/benchmark.md。时间与内存的定义见文档，尚无完整 WebUI 对照。
- 单后端程序在精简 PATH 下复测的 PNG 与之前的双端运行结果逐字节相同。解压版分别通过 AIO Turbo Q4_K 单文件加 jinchi_style_anima_v1 强度 0.35 的灯塔出图，文件位于 artifacts/AIO-{CUDA,Vulkan}-LoRA.png。tools/package.ps1 可以构建含依赖清单的三种 Windows 包。

## 已定位问题与后续

- 已修复 NVRTC norm 符号冲突、暂存槽复用期间的 CUDA 事件同步错误。可选 Vulkan 协作矩阵在非整块时曾触发驱动崩溃，现限制为完整 FP16 分块，默认仍为通用内核。
- Euler A / Simple 与 DPM++ 2M / Normal 在 384×256、8 步轨迹未达到阈值。共享输入逐步重放和独立 VAE 对照见 docs/samplers.md。下一步分离注意力归约、各层小误差与采样历史放大，保持原始报告和阈值。
- 补更多 GGUF 量化组合和带缩放的 E5M2 真实整模、更多种子、文本 LoRA、Turing 22 GB、AMD 及 Linux 实机、完整 Forge/ComfyUI 公平对比。fenrir 样本实际是 LoKr + DoRA，已拒绝按普通 LoRA 执行。3.8B 也需独立连接器。继续按 ROADMAP.md 跟进。
