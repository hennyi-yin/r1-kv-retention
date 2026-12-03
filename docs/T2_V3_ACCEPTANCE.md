# T2 v3：实验协议与判定标准

日期：2026-12-02。状态：**CPU 工程验收完成；GPU pilot、主实验和研究结论待验证**。
依据：用户提供的 9 页《r1-kv-retention 冲刺任务报告》，以及实际远程分支审计。
这是一份在 final 结果出现前制定的方案，不承诺 RL 必然优于基线。

## 1. 代码归属与版本边界

以 kaffy811 的 canonical prefix-v2 为基础：T2 提交 `02b0f0d6e5f81d6b2bbbc0760bed91e98c7f5c17`
已经是本次基线 main `3f51d7c9ea8e54c7aad3a77070f7d8e894b23839` 的祖先。
保留其原始位置、前缀冻结、严格评分、验证选择和原子恢复流程，新增 `scripts/t2v3/`。
T1/T3 作为共享接口依赖；不采用已撤回的另一套 T2 算法或九次训练作为当前研究证据。

读取时远程有两个分支：`main`、`T3-taskP`，并非 PDF 所述的五个未合并分支。
main 已含 canonical T2、review 修复、native T1 和实际 T3 实现。
Task P 来自 `T3-taskP@98e762a321e07435d9b5c3c9d4a628804406a34e`。
生成逻辑、文本、seed、输入布局沿用该分支；本次将 context hash 改用 T3 的 `sha256:` 前缀表示，
并统一两个 pinned stop token 与 random 逐题 seed，避免 join 或轨迹不匹配。v2 历史数据不重写、不换标签、不充作 v3 结果。

## 2. 任务、可见信息与奖励

Task P 是 1,024-token 前缀，按原始位置每 16 token 一块：3 个 header 块、8 个 ACTIVE、28 个 ARCHIVED、25 个 noise。
只问 ACTIVE 记录；位置 first/middle/last 分层。输入和标签分开。
策略观察只来自当前驻留 K/V 与当前容量，不能输入问题、被问记录、gold、`askable_spans`、`block_kinds` 或 future schedule。
这些标签只在 rollout 结束后进入训练奖励计算。

训练停在前缀冻结时，不输入问题、不生成答案：

\[
 r_i=\frac{1}{|S|}\sum_{(a,b)\in S}\mathbf1[\{a,\ldots,b-1\}\subseteq K_i].
\]

Task P 的 S 是全部八个 ACTIVE code span，奖励步长为 1/8；不是只数未来被问的 span。
Task U 保留作者原来的 32-record 任务，S 是全部 32 个 code span，步长为 1/32。
U 的原始输入、随机性和评分不变，仅为 v3 包装补充全部 span 与 T3 hash。

这是一种有监督标签构造的代理奖励，评估时策略不能访问这些标签。
它不等于语言模型 EM；代码 span 删除后，其他 token 的隐藏状态也可能携带信息。
Task P 按被问位置分层采样，全部八个 span 的等权平均也不能直接当作其真实问答成功概率。
PDF 引用的旧数据相关性不能代替新任务校准。

验证、checkpoint 选择和 final 必须生成答案并使用严格四位 ASCII 数字 EM。
训练 reward 日志明确 `reward_is_EM=false`、`generation_skipped=true`。
Task P/U 的真实答案遵循 T3 `t3-strict-code-v1`；SQuAD 保留 T3 原有 scorer，禁止跨任务换标签。

## 3. 内容特征与策略

第 14 层（零起始索引）V 为 `[1,H,T,128]`。先对 heads 求均值，再按当前驻留 token 的原始 block ID
分别 mean/max pooling，拼为 256 维。乘固定 Gaussian 投影 `P[256,16]/sqrt(256)` 得到 16 个内容特征。
P 的 seed 固定为 `20261202`，作为 buffer 写入 checkpoint；所有 policy seed 共用，加载时核对实际矩阵与 hash。
不训练 P，不反传到 K/V 或冻结的 Qwen。

保留原 9 个特征，合计 25。每一步只对**仍可删除的候选块**做 z-score：位置、K/V RMS、block fraction、block ID 与内容列。
resident、capacity、capacity delta、bias 四列保留原尺度，避免把共同状态归一化掉。
单候选与常量列不得出现 NaN。

策略为 `25 → 64 → Tanh → 1`，再除以可学习温度 `exp(log_tau)`。
温度 log 参数约束在 [-4,2]；共 **1,730 个可训练参数**，另有 4,096 个冻结投影值。
内容消融仍用同一网络与投影形状，训练和推理都将内容输入置零，不能只在测试时置零。
`history_features=false` 仍支持 capacity-delta 消融，但不计作已运行的 T2.5。

## 4. 向量化删除的语义

`block_ops.py` 使用 unique/inverse、index_add 和 scatter_reduce 聚合，避免逐块扫描完整 K/V，
也不构造候选块数 × token 数的稠密 membership 矩阵。
一次 enforce 先计算驻留块统计，随后逐个采样删除动作，每步更新候选集合、resident 和候选归一化。
log probability 必须是当前条件分布的 log probability；不能用一次 softmax 的 top-k 代替序列采样。

选择完需要删除的块后，对所有层/head 只执行一次物理 gather。
中间没有模型 forward，存活块的 K/V 不变，因此可延后物理移动。
保护 sink 原始位置 <8，保护末尾 48 个原始位置所覆盖的 resident 块；保留空洞、部分块、原始 RoPE 位置。
容量恢复不得恢复已删除 token。

recent/random/position_only 不算 K/V 特征，日志用 null 表示未计算的 K-score，而非伪造零值。
K-norm 只算 K；RL 才算完整特征。T3 分析会跳过未测的 score spread。
CPU 测试验证旧 v2 greedy 结果及 v3 逐步采样/log-probability 等价。
GPU reduction 次序、实际加速幅度和 workspace 峰值仍须 T1 实测，不从 CPU 测试推断 GPU 提速。

## 5. 组内基线训练器

每次更新取 8 个 case，每个 case 和同一 schedule 固定后采样 G=4 个独立动作轨迹，再更新一次参数。
所有 rollout 使用更新前同一策略。每组使用 leave-one-out 基线：

\[
 b_{-i}=\frac{1}{G-1}\sum_{j\ne i}r_j,\qquad
 A_i=r_i-b_{-i}=\frac G{G-1}(r_i-\bar r).
\]

A detach；不按本组标准差缩放。与直接减包含自身的组均值相比，这避免 G=4 时 score-function 梯度的 3/4 缩放。
对同 case/schedule 的独立采样，其他 rollout 的 return 不依赖当前动作；这是终端代理 reward 的无偏组基线。
这不意味着对真实 EM 无偏。小枚举测试直接核对期望梯度。

loss 是组/rollout 平均 `-A_i * sum_t log π(a_t|s_t)`，加 `-0.003 * mean(action entropy)` 正则。
使用 Adam lr=0.003、梯度裁剪 1.0。不是 PPO，没有 importance ratio、clipping、旧样本重用，也不宣称完整 GRPO。
entropy 是归一到每条轨迹动作数的正则诊断；报告原始值及除 log(candidate_count) 的值。
熵下降仅说明偏好变化；熵接近零且 reward/EM 没改善应排查塌缩，不能视作“学会”。

每个 update 原子保存参数、投影、温度、优化器、动作 RNG、训练日志与验证选择状态。
只从连续的已提交 update 恢复，忽略 `.tmp`。源码、模型、配置、case bank 不同就拒绝恢复。
验证最优取严格 EM，平分选最早的已验证训练 checkpoint；initial 作为独立对照，不冒充训练输出。
保留 `initial.pt`、`best.pt`、`final.pt`，完整文件和 update journal 均有 SHA256。

## 6. 预声明矩阵与公平性

| 阶段 | 任务/设置 | seed 数 | updates/run | groups/update × G | trajectories/run |
|---|---|---:|---:|---:|---:|
| pilot | P：fixed、shock | 各 1 | 12 | 8 × 4 | 384 |
| main | P：fixed、episode_random、shock | 各 3 | 48 | 8 × 4 | 1,536 |
| 内容消融 | P：shock、content=false | 3 | 48 | 8 × 4 | 1,536 |
| 对照 | U：fixed | 3 | 48 | 8 × 4 | 1,536 |
| CPU fixture | P：fixed；非 LLM | 1 | 4 | 2 × 4 | 32 |

policy seed 为 7917/15511/29009。case order、schedule RNG、action RNG 分开记录。
每 run 256 个训练 context、384 次 case-group visit，不是 1,536 个独立问题；G=4 不是额外的独立数据。
各设置/seed 共享 case 顺序，episode_random 的同组四次共享该组 schedule。
fixed=448；random 1/4 groups 用 256、3/4 用 512；shock=512→256→512，低容量占前缀 1/4。
三者名义 token-weighted capacity 都是 448；实际 occupancy 因策略和不可逆删除而不同，另行记录，不能偷换为名义预算。

验证 24 个 case（每位置层 8 个），仅 `fixed_448` 与训练 `id_shock`，每 8 updates 验证，末次也验证。
主 run 共初始 + 6 次验证，每次 48 个 case/schedule episode。
`early_drop`/`late_drop` 保留作时点泛化，不用于选 checkpoint。
二者 chunk boundaries 相同，min/max=256/512，低容量均 256 tokens，累计名义预算均 458,752。

配置目录 `configs/t2/v3_bf16/` 为候选，包含 9 main +3 ablation +3 control +2 pilot +1 CPU。
无 GPU 结果时不会生成通过的 freeze。正式主训练由 CLI 强制核对真实 pilot freeze、源码、gate 和配置 hash。
正式统计还需 T3 独立冻结新 Task P、作者 Task U 和自然文本 manifest；原 T3 的 syn-v1 final 不能自动冒充这两个新输入版本。
候选 final 规模建议沿用 T3 的 96 synthetic cases/任务（各层 32），但必须在 pilot 功效/耗时估算后由 T3 冻结；本次不生成 final。

## 7. 分级判定：实现、开跑、研究结论分别验收

### A. CPU 工程验收

以下全部通过才算本次代码交付完成：

- 25 维特征与独立逐块参考一致，包含空洞/部分块；固定投影、1,730 参数、温度和梯度隔离正确。
- 一次物理 gather；cheap baseline 无 K/V 特征计算；v2 greedy、v3 序列采样与逐次物理删除参考一致。
- 真正禁止 query forward 的 spy 检查通过；改未来问题不改变前缀特征与动作；保护/容量/不可恢复删除均通过。
- LOO 期望梯度枚举通过；可观察两动作正对照能学到目标动作概率 >0.95。
- 中断恢复与未中断训练参数逐位相同，无重复日志；投影篡改、跨精度/源码/配置恢复被拒绝。
- T1/T3 加载新格式；prefix、prediction、context hash 对齐；CPU/mock 不得填正式九检查点矩阵。
- 本地 pinned tokenizer 校验 Task P 布局和全部 span、Task U 全部 32 span；训练/验证 hash 不重复，final guard 有效。

### B. GPU pilot 的开发 go/no-go

必须先在实际请求精度重跑 gate。沿用既定数值阈值：各项 max JS <0.001、argmax agreement ≥0.95，
且真实 K/V storage 减少、删除不可恢复；同时跑 v3 Task P 的 T2/T3 前缀和生成答案一致性检查。
**FP32 的语义检查不能标作 BF16 数值通过**。BF16 失败应排查或另行冻结全部 FP16 研究，不放宽阈值、不混合精度。
main 的旧 FP16 v2 系统数据不是新 v3 的通过证据。

`diagnose` 对 fixed 和 shock 两个 pilot 的 best 与各自 initial 做同题配对，三个启发式和 full cache 共用一次结果。
每个 pilot 同时满足以下预声明开发阈值才自动允许 freeze：

| 检查 | 阈值 |
|---|---|
| 实际精度 gate | pass |
| Task P full-cache validation EM | ≥0.90 |
| 训练中四个 reward 不全相同的组比例 | ≥0.20 |
| 梯度有限、LLM 冻结且 hash 不变 | 全部通过 |
| 训练 query policy calls、生成 token | 均为 0 |
| best 相对同初始化 untrained 的配对 validation EM | ≥+5 个百分点 |
| best 相对 validation 最强 constrained baseline 的 EM | ≥+5 个百分点 |
| proxy/EM 校准 | 已检查；描述性 Pearson r≥0.20，非退化 |

相关性使用 baseline + initial + learned 的前缀状态，另报 policy-only 的相关性；若后者饱和则为 null。
重复 case/方法/schedule 不作独立样本，不从该相关性算 IID p 值。这是开发阈值，不是论文显著性检验。
24 个 case 和单一训练 seed 很小，达到这些点估计也不能宣布研究成功。
当前 `position_only` 是作者 v2 的 deterministic recent 别名，不把它列为额外独立基线；
T3 如增加真正的位置学习策略，需在 final 前补入 baseline freeze 和配对评估。

按 PDF，在 **12/5 中午**检查信号；没有信号则保存负结果，不无限调参。
截止时区需团队确认；在确定前按共享课程时区 America/New_York 记录运行时间。
负结果是有效交付，不要求为了通过阈值删除失败 seed 或重选验证题。

### C. final 研究结论

主张“内容策略有效”的预声明 primary 为 **Task P shock**，在 early/late 上的 case 内平均 EM。
fixed、episode_random、单独 schedule 和标记换词为 secondary，不能看到 final 后挑最好的一列当 primary。

1. 与 validation 上事先选定的最强 constrained baseline 比较，配对差值 95% bootstrap 区间下界 >0。
   若要声称优于所有或事后最强 baseline，必须对全部预声明 baseline 对比给出同时区间/多重比较校正。
2. 与同 seed/P 的 initial、与重新训练的同预算 content=false shock 各比较；不能以两条各自 CI 是否重叠代替配对差值。
   三个机制性对比都要报告效应大小、95% 区间；强联合宣称采用 Holm 校正，显著性家族 α=0.05。
3. 三个 seed 一律保留。case 内先平均 seed，再按 case 的位置层 resample 10,000 次；所有方法、seed、early/late 保持配对。
   同时报每 seed 效应与均值/SD。该 CI 条件于这三个 seed，不推断训练 seed 总体，更不把 96×3 当 288 个独立问题。
   沿用 T3 bootstrap RNG seed `20261124`。SQuAD 按文章整簇重采样，不能把同文章各题独立抽样。
4. Task U“相近”需要等效判定：预先约定 ±5 pp margin，配对 95% 区间完全落入才称等效。
   仅“不显著”或 CI 跨零只能称证据不足；pilot 需估算该判定的功效，不保证 96 题足够。
5. oracle 是读取 ACTIVE 标签的**特权参考**；full cache 是不受限参考，都排除出 constrained baseline 排名。
   它们不是语言模型 EM 的数学上界。oracle、真正的位置学习 baseline、Task P/U final manifests 由 T3 完成。
6. final 打开前冻结 checkpoint index、样本量、所有算法/提示词/精度、scorer、baseline、primary/secondary 和分析代码。
   同一冻结矩阵只评估一次；基础设施失败只重试缺失单元，不能换 prompt、threshold、seed 或挑选 case。
7. T1 在相同输入和 schedule 下报告实际驻留 KV、峰值分配、临时 workspace、选择/compaction/总耗时；
   warm-up 与重复测量分开。只在真实匹配成本测量支持时声称系统收益，不从结构优化直接声称提速。

T2.4 需要九个真实训练及审计通过，当前 0/9。
本次内容消融实现完成但实验 0/3；原 T2.5 capacity-history 消融也没有新增实验。
自然文本迁移、正式统计与成本复测仍是 T1/T3 联合验收，不能因为 CPU suite 通过就勾选完整 M3。
