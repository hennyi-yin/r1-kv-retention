# T2：RL 训练与消融实验方案

**2026-12-01兼容更新：** 本文保留最初t2-v1方案及其统计约定。按用户要求，新执行版本采用远程T3协议的严格EM、prefix后冻结、448平均容量与late-minus-early终点，见[T2/T3兼容规则](T2_T3_COMPATIBILITY.md)。两个版本的数据和checkpoint不可合并为同一比较；本页后文不自动构成新版主训练冻结记录。

版本：2026-11-15 / `t2-v1`。依据仓库基线 `a44dc3d7a0353b7ce4ff0636f26a0df3251907b3` 的 [MILESTONES](MILESTONES.md)。M1/M2 执行细则见 [T2_M1_M2_PLAN](T2_M1_M2_PLAN.md)，实际执行状态见 [T2_EXECUTION_REPORT](T2_EXECUTION_REPORT.md)。

本方案的标准是可证伪、可审计和可复现。任何实验都不能保证审稿人没有异议；尤其三训练 seed 的结论强度与课程算力上限必须明确。此文是候选协议：M2 的真实 GPU pilot 完成后才冻结样本量与最终配置，当前未打开最终测试集。

## 1. 研究主张与不可越过的边界

**核心问题：在相同任务序列、更新次数、控制器结构及尽可能接近的平均容量下，固定预算、episode 间随机预算、episode 内冲击三种训练分布，如何影响未见预算轨迹上的检索质量？**

T2 不以“RL 必须优于启发式”为成功条件。零收益、差收益与容量历史特征无效都可以成为有效结果，前提是训练、环境和任务信号通过检查。

| 预先定义的分析 | 估计对象 | 允许的解释 |
|---|---|---|
| 唯一主要对比 | shock − episode_random，在 early_ood/late_ood 上等权平均的提取式代码 EM 差 | 对本任务、模型和三组已训练策略的条件性比较 |
| 次要对比 | shock − fixed；episode_random − fixed | 训练分布敏感性 |
| timing 分析 | 每种策略的 EM(early) − EM(late)；以及训练设置间该差值的差 | 相同最小/最大/累计预算下移动冲击时点的影响 |
| 一项可选消融 | shock 完整特征 − shock 去容量变化特征 | 瞬时容量变化量是否有增益；不是完整历史或所有容量信息的消融 |

主要效应量以百分点表示，原假设为差值 0，双侧区间。事先设定具有实际意义的差值为 **5 pp**。不能用“p > .05”认定等价；等价需要区间整体落在事先规定的 ±5 pp 内。只有 3 个独立 seed 时不承诺对训练随机性的总体显著性。

**不改变原任务可见性。** 查询在文档之后到达。淘汰时不能访问未来问题、gold、答案位置、未来容量或完整缓存参考输出。与先前讨论过的 query-first 重构不同，这次严格遵循当前里程碑；如未来另做 query-first，必须作为新的任务版本单独报告。

## 2. 形式化与算法

这是有限时域、外生预算驱动、带硬容量约束的 POMDP。潜在状态含驻留 KV、已读与未读 token、逻辑位置、预算过程；控制器仅接收候选块当前可观测特征。episode 从文档流开始，到 query 处理和最多 12 个生成 token 后结束；一次淘汰一个块为一个动作，γ=1。

主控制器延用原型：逐块 `9 → 32 → tanh → 1`，353 参数。所有层/头同步删除同一个逻辑位置块，块大小为 16 个原始位置；候选数量可变。sink `<8` 与最近 48 个位置所相交的整个块都保护。由于按块闭包，受保护规模可超过 56 token。合法候选必须由环境生成；非法动作不应先采样再惩罚。按块删除可能造成最多约 15 token 的容量闲置，必须记录实际驻留量。

特征顺序固定，保存在配置和检查点中：

| 列 | 特征 | 来源与限制 |
|---|---|---|
| 0 | 块平均逻辑位置 / 当前最大逻辑位置 | 不使用答案位置 |
| 1–2 | 最后一层 K/V RMS / 10 | 均从当前驻留张量提取、detach |
| 3–4 | 当前驻留 token 数 / 1024；当前容量 / 1024 | 当前公开预算 |
| 5 | 当前容量变化 / 1024 | 仅当前变化，不含下一步轨迹 |
| 6 | 块实际 token 数 / 16 | 包括部分块 |
| 7–8 | 原始块 ID / 128；常数 1 | 原型兼容；位置捷径需用 baseline 解释 |

不在主实验中同时升级 PPO、网络规模、奖励和数据，否则无法解释训练分布效应。PPO/SCST 可作为后续研究，本次九个主运行都用同一 REINFORCE。

主奖励保持终局二值：生成文本中第一个四位代码是否等于 gold。准确名称为 **extracted-code EM**，不是严格的整段字符串 EM。T3 应另存严格字符串 EM 与格式失败率作诊断。scorer、chat template、EOS 和生成长度在 M2 冻结。自然任务由 T3 定义 normalization 与 EM/F1，不使用代码提取器。

对 batch 中第 i 条轨迹，使用：

`L = mean_i[-(R_i − b_old) * sum_k log π(a_ik | o_ik)] − β * mean_i mean_k H(π_ik)`。

`b_old` 是 batch 开始前的 EMA，初值 .5；优化后更新为 `.9*b_old + .1*batch_reward_mean`。不能把当前样本的奖励先混入 baseline，也不做依赖当前 batch 奖励的 advantage 标准化。终局回报不按动作数除，否则改变优化目标；同时记录决策数，解释不同预算造成的梯度尺度变化。Adam lr .002，β=.01，梯度范数裁剪 1；每 batch 一次更新，不重用 rollout。

LLM `eval()` 且全部 `requires_grad=False`，前向 `no_grad`；只有控制器优化。主训练按分布随机采样动作，验证/测试 argmax，平局按稳定逻辑块顺序处理。保存并隔离初始化、动作、数据和预算 RNG。

## 3. 三种训练分布与公平性

| 设置 | 文档期间容量 | episode 数 / batch / 更新（候选主配置） |
|---|---|---|
| fixed | 恒定 384 | 8192 / 32 / 256 |
| episode_random | 每条恒定 256 或 512；全运行各一半，随机打乱 | 8192 / 32 / 256 |
| shock | 512 → 256 → 512；低谷长度 floor(L/2)，从 floor(L/4) 开始 | 8192 / 32 / 256 |

三个设置共享同一训练 case 顺序、同一 feature schema、optimizer、validation 次数。policy seed = **7917、15511、29009**；action seed = policy seed + 70000；schedule seed = 93001，不随 policy seed 改变。数据按固定 namespace 和索引生成，避免把不同数据运气误当初始化效应。三个 seed 配对仅用于降噪，不把它们视为相同策略。

真实平均容量必须按 `Σ(chunk_tokens × capacity) / Σ(chunk_tokens)` 计算，不能只比较名义均值或对 chunk 等权平均。shock 在奇数 L 时存在不到一个 token 的离散误差；episode_random 的等 episode 计数不保证变长输入下 token 加权均值精确相同。M2 输出逐任务长度、预算直方图、驻留量、动作数和训练总 token；均值差超过 1% 时，先在训练/验证数据上调整配额或由 T3 使用等长任务，再重新冻结，不能在最终结果后补救。

即使均值相等，fixed、episode_random、shock 的容量分布、极值暴露和动作数仍不同。主结论是**训练分布的总效应**，不能声称完全隔离了“纯时序训练效应”。若要进一步作这种因果主张，须另加具有相同容量边际分布、不同时间相关性的训练对照；不挤占本次核心九运行。

模型固定 Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，BF16，Transformers 4.57.6。保留仓库验证过的 CUDA 环境；不把 Mac CPU/其他模型的指标混入表格。主训练时长与显存须由 T1 GPU 实测，不能拿本地符号后端吞吐估计。

补充执行路径可用Apple MPS/BF16，但必须重新通过真实模型工程gate，且在冻结时记录后端；MPS设备预检通过不等于算法实验完成。原型与T2默认仍为CUDA。主比较中的全部运行须统一后端，不能跨CUDA/MPS混合成三个seed。

根据算力可得性也允许在Colab/T4上采用FP16冻结LLM、FP32控制器，先重新生成记录`precision=fp16`的候选矩阵并过工程gate，再冻结全部三设置/三seed。FP16并非已验证BF16的无损替代，不可在同一主比较中混用。2026-11-15已完成该路径的三设置M2 pilot，见[真实结果分析](T2_COLAB_M2_RESULTS_20261115.md)；主队列资源与时长仍需冻结。正式数据点注明GPU、精度与软件版本。

## 4. 配对评估轨迹

每个 case 长度 L，固定 64-token 基础边界，再把三种冲击窗口端点加入公共边界集合。**所有方法、所有 schedule、full-cache 共享此集合**，最大 append 为 64。这样即使末块不满 64，低谷长度和累计容量也严格匹配。

| schedule | min/max | 低谷起点 / 长度 | 用途 |
|---|---|---|---|
| fixed_256 / 384 / 512 | 256 / 384 / 512 | 无 | 固定预算泛化曲线 |
| shock_train | 256/512 | floor(L/4) / floor(L/2) | ID 参照 |
| early_train / late_train | 256/512 | floor(L/8) / floor(3L/8)，长度均 floor(L/2) | 未见时点、已见幅度 |
| early_ood / late_ood | 192/576 | 同上 | 未见时点与幅度，主要分析 |

成对轨迹必须逐 case 验证 min、max、低谷 token 数、chunk 边界、token 加权累计预算完全一致。query 和 decode 继续使用文档末容量；以上早晚配对均在问题到达前恢复，尾部预算相同。不能用“未来会恢复”恢复旧张量或重新 prefill 先前内容。

预算下降在下一 chunk **之前**执行；append 后再次 enforce resident cap。允许 append 临时 KV 和 index_select compaction 工作区，但不计入“驻留 KV cap”，峰值显存必须另外统计。若部署目标要求任何瞬间都不超过 cap，这个实现不满足，论文应准确界定约束。

## 5. 数据、可学习性与基线

T3 拥有最终 case、split、scorer 和自然任务。T2 附带的 synthetic-v2 只提供可运行交接起点：train/validation/test seed namespace 分别为 1,000,000 / 2,000,000 / 3,000,000；目标位置按 index mod 32 分层。case ID、tokenizer revision、token 序列和任务内容 hash 都应冻结。原 pilot 的 31000 系列与 41000 系列不得进入新测试集。仅 seed 不重叠不等于语料无泄漏：T3 还需按规范化上下文/来源去重，并在自然 QA 中按源文档隔离 split。

主测试候选 synthetic n=1024（每位置32例），自然任务 n=256（按源文档聚类），以 M2 power/runtime 冻结为准。验证集候选 n=128，M2 n=32。训练独立任务8192条，未在主流程中重复抽样；如调整训练规模，三个设置全部同步调整。测试 manifest 不交给训练入口；当前命令行只支持 validation pilot，正式 T3 evaluator 需要独立实现与评审。

**学习前提检查：**

1. T1 先证明位置/因果掩码、压缩与同状态 mask 等价、不复活、pre-drop/post-append 以及 query/decode cap。任何一项失败都不能解释 RL 质量。
2. T3 在验证集报告 full-cache 可回答率及区间；建议合成任务 ≥90%。自然任务若不可回答，只在验证数据改上下文/模板；不得事后筛选测试错误题来提高结果。
3. 在相同验证 case 上报告 full、recent、K-norm、random、未训练 controller。测量成功/失败频率、动作熵、答案位置分层结果。二值奖励全零或全一时先定位原因，参数发生变化不代表学到了任务。
4. 可选 privileged oracle 只用于回答“压缩是否保留了可用支撑”，使用 gold/未来 query 的结果必须单列。由于改变 KV 会影响中间计算，full-cache 与 privileged oracle 都不是严格的数学性能上界。不能由 cache 覆盖比例直接推出真实 LLM 的准确率上界。
5. 若 oracle 与最好启发式 gap 很小、观察特征对保留价值无预测力，或 query-late 任务天然接近交换对称，则接受“当前信息下收益有限”。先做观测信号诊断，不能不断调参直到显著。

主要 constrained baseline：**sink+recent（最旧合法块优先删除）**、最后一层 **K-norm**（RMS 最小者删除）、uniform random eviction；所有方法使用完全相同保护块、分块和 enforce 时机。full-cache 单列作参考，不放进同预算排名。加入未训练 controller 和 position-only scorer 作为捷径诊断；如不增加该运行，需明确位置特征贡献未充分排除，不能宣称模型学到了内容语义。

随机 baseline 候选 5 个独立动作 seed，先在每个 case 内平均，再按 case 估计区间；不能把随机动作重复当新题目。当前 pilot runner 的 random baseline 每 case 一个由 task seed 导出的流，足以 M2 对接；最终多动作 seed 由 T3/T1 evaluator 扩展后验收。

**自然任务候选（供T3签收）：** 使用 [SQuAD 1.1原始数据与评估资源](https://rajpurkar.github.io/SQuAD-explorer/)，保持query-late；1个含答案原段落加同split的干扰段落，段落顺序按case seed打乱，整体文档限制在768–1024个Qwen token。不得截断正段落中的答案span；不符合静态长度规则的case在运行任何模型前排除并记录原因。候选只保留所有可接受答案均不超过8个模型token的短答案子集，以适配12-token解码；这是自定义SQuAD子任务，不声称官方benchmark成绩。validation从官方train抽取，独立测试从官方dev抽取，明确这不是SQuAD隐藏官方test。按文章title/规范化源文档隔离，限制每篇文章最多8题，记录实际独立文章数。候选128条validation、256条test，只用synthetic训练的policy零样本迁移；T3用官方normalization、gold别名取max的EM/F1，保留完整预测与引用。full-cache只在validation用于模板诊断，不能按test可回答性筛题；旧公开数据可能被Qwen预训练见过，因此这里只作为自然文本迁移检查，不声称排除了模型预训练污染。具体采样器和scorer adapter当前尚未实现，必须在M2整体验收前补齐。

若论文要进一步主张“序贯RL本身是必要的”，必须增加同特征贪心排序或监督scorer对照；仅比较三种REINFORCE训练分布和启发式不足以证明这一点。

## 6. 调参、检查点与可选消融

初始配置沿用已有 prototype，不给 shock 更多调参机会。M2 先跑每设置96条/12更新。若失败，分“实现故障”“奖励不可学习”“预算不足”处理，记录每次变更。候选共享 lr 最多 `{.0005, .002}`，探索 seed 使用独立的 99173；同样验证次数和预算，不逐设置各选最有利 lr。若开展此搜索，必须在 M2 冻结记录全部试验成本，九个正式配置须重新生成并记录新 hash。

主训练每32更新验证一次，按 `fixed_384` 与 `shock_train` 的均匀平均 EM 选 checkpoint；不能用主要 OOD test 时点选择。精确平局取最早已训练 checkpoint；未训练 step0 仅诊断、不参与选择。保留 best 与 final，论文用 best，final-only 作敏感性检查。所有设置有相同选择机会，任何失败 seed 不能静默删除。

可选消融限于 **shock 设置，三个相同 seed，额外三次运行**：列5强制0，列4当前容量仍可见，结构参数数目、数据、optimizer和预算都不变。训练与评估均置零；不能只在测试时破坏特征。该对比只检验“瞬时变化信息”，不能据此宣称完整历史信息无效；当前控制器无循环状态。若 M2 主任务未通过或时间不足，直接省略，保留核心九运行。

## 7. 统计设计与样本量

T3 按 `(task_version, case_id, schedule_id, policy_id, policy_seed, action_seed)` 验证唯一性和缺项。不同 schedule 及同一问题的多次生成不是独立样本。先在每个 case 内平均两个主要 OOD 时点和随机动作重复，再计算 shock−episode_random 的配对差值；三个训练 seed 分别列出及取等权平均。

**两类不确定性必须分开：**

- case 不确定性：固定已训练策略，对独立 case 配对 bootstrap 10,000次、固定分析 seed 601121。每次共同重采样所有方法、schedule 和训练 seed 的 case；自然任务按源文档而非句子重采样。报告差值的95%区间。
- 训练随机性：三个 seed 的全部得分和配对差值、均值、范围；可附 seed+case 交叉 bootstrap 敏感性图，但三 seed 区间很不稳定。不能把3×N当独立样本，不把3个值的 IQM 当稳健保证。三个配对 seed 的双侧精确符号检验最小 p 为 .25，因此“跨训练 seed 的显著性”不由大量测试题自动获得。

主要条件性对比可以报告配对 bootstrap 区间及配对置换敏感性检验；它们主要反映固定策略对新 case 的泛化。若要证明对训练随机性的总体优势，需更多独立训练 seed 和事先功效设计；本课程九运行不支持强总体主张。其他 pairwise 检验若报告 p 值，对预先列明的次要比较统一 Holm 校正；位置分桶和失败案例只作探索。

**功效先验不能用固定“500例够用”替代。** 对二值配对比较，pilot 估计不一致率 d，差值方差约为 `d − δ²`，80% power、双侧5%粗略所需 `n ≈ 7.85*(d−δ²)/δ²`。δ=.05 时，d=.2 约620例，d=.5约1563例，最保守接近3140例；若多个 schedule/seed 平均，应用 case 级差值实测方差并模拟 power。小 pilot 的 d 很不稳，应用方差上界或保守情景，不能只用最有利估计。

M2 在不打开 test 的前提下从 `{512,1024,2048,4096}` 中冻结 synthetic n：同时满足运行队列和对5pp的功效目标，否则明确改为精度受限估计研究。自然256例主要是外部有效性检查；不能承诺检出小差异。最终报告效果量与区间，无论方向和显著性均保留。

## 8. 学习诊断、成本与故障处理

每次更新存储 episode 计数、batch reward、EMA、loss、裁剪前梯度范数、熵和验证分数；每 episode 存候选数、淘汰位置分位直方图、特征绝对最大值、动作数、budget trace、当前 resident、任务与配置 hash。按 episode 与更新次数画学习曲线，wall-clock 曲线另列，不能把不同训练预算的曲线拼起来。

必须同时验证：所有梯度有限、控制器 delta L2>0、LLM无梯度且权重 hash前后一致、checkpoint reload logits一致、正奖励计数与失败计数、初始化和最终 greedy验证差异。二值无信号环境中的熵项或负 advantage 也能改变参数，因此“参数更新通过”仅是工程门槛。

T1 负责真实 GPU warm-up、CUDA event 同步测时和 peak reset。单独测 policy、compaction、LLM 与总时长；同 case/schedule 记录 resident KV bytes 和 peak allocated GPU bytes。先跑至少32条实测，估算九训练+验证+基线+测试+20%重试的队列；记录hash检查等一次性成本，不能误称部署决策延迟。

运行独立目录，禁止覆盖。失败写 failure.json；OOM/NaN不计作正确或零分题、不静默排除。基础设施失败同配置同seed重跑；方法本身反复失败必须在结果表显式标记。配置改动后所有受影响设置重新执行，不混合新旧版本。

## 9. 与 T1/T3 的交接合同

| 对象 | T2 提供 | T1/T3 需要确认或补足 |
|---|---|---|
| 运行矩阵 | `configs/t2/v1/` 三 pilot、九主训练、hash manifest | T1队列、实际启动/完成/失败状态、资源记录 |
| policy | `t2.policy.Retainer`；9列feature schema；greedy/采样；mask规则 | T1只传当前合法候选特征，稳定block顺序 |
| episode | 当前 `r1_feasibility.episode` adapter；task/schedule显式参数 | T1测试同输入同预算并保持逻辑位置；T3接入自然task/scorer |
| checkpoint | best/final；权重、config/hash、features、backend/model、optimizer、RNG、source hashes | T3严格校验backend，禁止symbolic策略充当Qwen结果 |
| 输出 | case/schedule/policy/seed、reward、text、trace、diagnostics | T3最终join和统计；T1显存/延迟字段，不拿空值充0 |
| scorer/data | synthetic-v2仅供交接示例；validation-only pilot | T3最终独立数据manifest、自然任务adapter、scorer版本、多random动作seed |

`TensorDiagnostic` 是仅使用 PyTorch 实体张量的物理删除与训练链路诊断，不运行语言模型；其终局 reward 是目标 token 存活。必须使用独立 backend ID，既不能标为 EM，也不能用其收益支撑研究主张。两动作正控制只验证有可观察信号时优化方向，既不是 KV 任务，也不是正式算法结果。

完整项目合并不以“文件能import”为结束：T1在相同case上运行至少一种heuristic和学习policy；T3无需改环境即可加载checkpoint；所有输出join零缺项；自然任务与GPU成本均通过后，才可勾选M2/M3完整完成。

## 10. 主报告交付与边界

最终至少包含：训练设置×测试schedule质量表（列出三seed）、配对早晚差值及区间图、自然任务结果、九条学习曲线/失败状态、系统成本表、可选消融、复现命令与版本。完整数据支持负结果，不把12例历史pilot或本地symbolic诊断混入主结果。

新颖性限于小规模、冻结Qwen、块级、预算变化下的训练分布研究；不声称通用KV压缩SOTA、不声称证明RL优越、不声称full-cache是理论上界。要达到更强会议论文主张，还需扩展模型/任务、更多seed、强现代压缩基线以及更充分学习型对照；本次先把里程碑要求做严谨。

## 方法依据

- [项目里程碑原文](https://github.com/hennyi-yin/r1-kv-retention/blob/main/docs/MILESTONES.md)：T1/T2/T3分工、九主运行、配对预算、冻结节点。
- [Agarwal et al., NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)：少量独立RL运行需要呈现统计不确定性，不能只依赖点估计。
- [Mao et al., ICLR 2019](https://arxiv.org/abs/1807.02264)：外生输入会增加策略梯度方差；该文不构成本文EMA基线的最优性保证。
- [Transformers 4.57.1 cache说明](https://huggingface.co/docs/transformers/v4.57.1/cache_explanation)：自定义cache循环须正确处理位置和past+current attention mask；本文仍以项目锁定4.57.6的实测为准。
