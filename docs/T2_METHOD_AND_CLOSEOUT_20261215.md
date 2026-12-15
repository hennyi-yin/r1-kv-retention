# T2 方法、训练与论文主张收尾 · 2026-12-15

T2 的实现、原始训练/消融分析及独立 L4 补充研究均已交付可核验材料。本 PR 等待 T1/T3
交叉复核；论文合稿和最终提交仍是共同工作。显著性不是工程完成的附加门槛。

本文件可作为论文的 T2 方法段落及结论口径。新结果见
[独立 L4 结果与复现](T2_L4_REPLICATION_RESULTS_20261215.md)；
原研究见 [三-seed 训练分析](T2_FINAL_TRAINING_ANALYSIS.md) 与 [B5](T2_B5_REVIEW_20261209.md)。

## 1. 问题、信息边界与动作

冻结 Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，LLM 使用 CUDA BF16、
eval 模式且不接收梯度。策略及固定投影使用 FP32。1024-token prefix 按64-token chunk处理；
容量在新chunk前下降时先执行删除，并在append后再次满足驻留上限。

动作对象是按原逻辑位置划分的16-token块。与最前8个sink位置或最新48个逻辑位置相交的
整块受保护；其余驻留块为候选。策略不观察未来query、所问题号、gold答案或reward标签。
prefix结束后选择被冻结，query/答案阶段不再调用策略或删除prefix KV。
因此prefix容量限制与query/答案append产生的存储要分开报告。

逻辑位置保持原值。物理删除对每层K/V执行相同保留索引，已删除位置不能在容量恢复时复活。
实现：[runtime](../scripts/t2v2/runtime.py)、[block layout](../scripts/t2/block_ops.py)、
[eviction](../scripts/t2/eviction.py)。

## 2. 25维特征与1730参数策略

| 特征 | 定义 |
|---|---|
| 9维已有特征 | 相对块位置、最后层块内token K/V RMS均值、当前驻留量、capacity、capacity delta、块大小、原始块编号、bias |
| 16维value-content特征 | 第15层（0基索引14）的V先在head上取均值，再在块内做mean/max pooling，拼接后乘固定随机投影 |

`value_dim=128` 时投影为 `256×16`，seed为20261202，初始化缩放为 `1/sqrt(256)`。
它是checkpoint buffer，不是可训练参数。内容与部分候选特征在当前剩余候选集上按列标准化，
标准差下限为1e-6；驻留量、capacity、delta及bias等共享状态保留其预定缩放。

策略为 `Linear(25,64) → Tanh → Linear(64,1)`，另有一个可训练log-temperature，
限制在[-4,2]后取指数，共1730个可训练参数。输出是**删除logit**：较高分表示更可能被删除。
训练按categorical分布采样，评估使用argmax。每删一块即更新候选集、驻留量和标准化特征，
下一次动作条件于剩余候选。

实现：[features](../scripts/t2v3/features.py)、[policy](../scripts/t2v3/policy.py)。

## 3. 向量化删除的精确范围

利用原逻辑位置的block ID构造layout，并用`index_add_`/`scatter_reduce_`汇聚块特征。
同一次capacity enforcement内，raw pooling只计算一次；动作仍按剩余候选顺序产生条件概率，
候选标准化在每次动作重新计算。动作之间没有LLM forward。

选够删除块后，一次构造token保留mask，各层分别一次`index_select(...).contiguous()`物理压缩。
这减少了重复pooling与中间gather，但没有把相关动作改成独立并行抽样。
resident cap、append暂态和压缩workspace不是同一个内存口径；实现优化本身不构成端到端提速证据。

## 4. 组内leave-one-out代理奖励训练

训练停在prefix freeze，不生成query/答案。Task P的代理奖励为8个可问ACTIVE code span中
被完整保留的比例；Task U控制实验对全部32个code span使用相同的完整保留判定：

$$R_i=\frac{1}{M}\sum_{m=1}^{M}\mathbf1[\{a_m,\ldots,b_m-1\}\subseteq K_i].$$

奖励使用生成器提供的所有可问span元数据，等权计算，不依赖未来实际被问的目标；这些标签
不作为策略输入。这是带合成任务监督的代理奖励，不能称为无需标签的学习，也不等于生成式EM。
Task P的`askable_weights`不参与当前冻结的等权代理。

一个case/schedule形成G=4条随机rollout的组，优势为：

$$A_i=R_i-\frac{1}{G-1}\sum_{j\ne i}R_j.$$

优势detach且不做组内标准化。令`log p_i`为整条prefix删除动作的log概率之和，`H_i`为该
rollout动作熵的均值，则组目标为：

$$L_g=-\frac1G\sum_i A_i\log p_i-\beta\frac1G\sum_i H_i.$$

每个更新B=8个case group。每组对`L_g/B`执行backward，释放该组图；积累8组后裁剪梯度
并仅做一次optimizer step。最大同时保留G条rollout图，保持既定平均目标。
Adam学习率0.003，熵系数0.003，梯度norm上限1.0。没有对LOO或proxy相对其他训练器的
独立对照，因此不声称该训练目标具有已验证的算法优势。

实现：[objective](../scripts/t2v3/objective.py)、[proxy](../scripts/t2v3/task_adapter.py)、
[trainer](../scripts/t2v3/training.py)。

## 5. 训练、配对与选择规则

| 设置 | 训练capacity | 名义均值 | prefix token加权实际驻留 |
|---|---|---:|---:|
| fixed | fixed_448 | 448 | 364 |
| episode_random | case group间按1:3混合fixed_256/fixed_512 | 448 | 358 |
| shock | id_shock：512→256→512 | 448 | 312 |
| projection_masked | 与shock相同，投影输入16维置零 | 448 | 312 |

每run：256-context训练bank，48更新×8组×4 rollout＝1536 rollout。
共同data/schedule seeds固定为93002/93001；action seed为policy seed+70000。
同seed的四组共享初始参数、bank、数据顺序及投影。mask改变输入，因此两组初始函数和EM可以不同。
名义capacity相同不表示训练的实际驻留量相同。

每8更新在同一24题×`fixed_448`/`id_shock`上生成答案，严格四位ASCII code EM用于选择。
只在更新8/16/24/32/40/48中选最优，平局取最早；initial仅作为诊断，不参与best selection。
这些被反复检查的validation分数及其最大值有选择偏差，不是final泛化估计。

更新journal保存策略、optimizer、action/PyTorch/CUDA RNG状态及数据/源码绑定。
恢复只从已提交更新开始，完成run按哈希不可覆盖。L4队列中一个run从已提交更新28恢复，
继续29–48；其余31个完成run的1860个文件以及原28个更新提交均保留。

## 6. 消融与两个研究的界限

原研究为3个seed、9 main+3投影消融+3 Task U控制，P/U/QA各96题。
本次补充研究是8个seed、24 main+8投影消融、192道新Task P题和六条未见轨迹。
L4队列的32个检查点均为同环境重训，不是旧计划的“12原文件复用+20新增”。
独立队列修订在新final结果出现前获授权；新schema、新plan ID及32个精确SHA与父计划分开保留。
两套研究不拼接seed或p值。原始Task U/SQuAD负结果不因新Task P结果被替换。

投影消融在训练和评估中都屏蔽特征9:25，保留K/V统计、位置、capacity及history等输入。
它不是完全无内容的对照，且仍会准备投影特征，不能用其耗时识别删除投影代码的收益。

## 7. 论文主张与限制

| 项目 | 证据与表述 |
|---|---|
| 原Task P质量收益 | 相对24题validation预选random，+48.6pp；区间条件于原3个训练seed |
| 原学习效果 | 相对同seed未训练初始化，+38.4pp；不等于证明LOO训练器优于其他算法 |
| L4描述性质量 | shock86.63%，fixed84.84%，episode_random84.61%，mask85.43%；均值不替代检验 |
| shock独特优势 | 两项主要Holm p均0.1641，未获支持 |
| 投影增益 | +1.20pp，Holm p0.4375，未获支持；不等于无效或等效 |
| 泛化 | Task U等效性未建立，SQuAD未显示迁移优势；保留原负结果 |
| 系统收益 | 可报告受约束的物理KV及额外选择开销；没有服务吞吐/延迟优势的证据 |

新研究的主单位为8个配对训练seed，六轨迹先在case内等权，再平均case和seed；
41664条运行不是41664个独立训练重复。主检验枚举256种双侧符号组合并对三项做Holm校正。
10000次配对crossed seed/case bootstrap为未校正的辅助近似区间；不能以其正下界替代主检验。
原研究bootstrap零尾部计数仍写作“0/10000 opposite-tail”，保留有限模拟分辨率说明。

建议论文结论：训练后的保留策略在受控结构化检索中取得质量收益，但当前研究未确认shock
训练及投影特征的增量优势，跨任务表现和系统开销揭示其适用范围。

## 8. T1/T3复核清单

- **T1：** 核对32个训练run/1536更新与恢复保留记录、BF16资产、驻留/暂态口径及执行闭环。
- **T3：** 独立重评分41664行；核对192题、六轨迹、8seed、精确p/Holm与辅助区间，检查负结果措辞。
- **共同：** 核对本 PR 依赖的T3 #24父计划和T1 #23训练交付；检查当前论文/代码版本索引。
- 本 PR 不自动合并依赖、不改变原冻结源码/配置/统计、不启动新的GPU任务；复核通过后再合并。
