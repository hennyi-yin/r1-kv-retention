# T2 M2：Colab 实验结果与审稿分析

运行日期：2026-11-15；分析更新：2026-11-16。运行 ID：`t2_m2_retry_n3e0oy42`。

**结论：T2 的真实模型训练和 validation pilot 已完成，工程链路通过；当前没有足够证据支持 RL 优于启发式，或 shock 训练具有稳定优势。较强的探索性现象是：相同累计预算下，晚期容量冲击比早期冲击更有害。** 这是一个有用的 pilot，尚不是完成的主实验。完整项目 M2 仍缺自然任务、正式系统成本与样本量冻结，M3 九次主训练仍未完成。

## 1. 数据来源与可审计性

- 完整归档：`t2_m2_retry_n3e0oy42_complete.zip`，70 个归档条目，CRC 校验通过。
- SHA256：`acc9c3269d6ef09dbcb93cc575124513eab12aac7dde5f30cfca210d33b5cccb`。项目副本在 `results/colab_archives/`，无需再下载阶段 ZIP。
- 环境：Tesla T4，显存约 14.56 GiB；Python 3.13.16，PyTorch `2.14.1+cu130`，Transformers `4.57.6`；冻结 LLM 使用 FP16，控制器 FP32。
- 模型：`Qwen/Qwen3-1.7B`，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。各运行 manifest 另存逐文件源码 hash，不能只依据基线 Git commit 复现未提交的改动。
- 三设置各 96 个训练 episode、batch 8、12 次更新，共享任务顺序、初始化 seed 7917、动作 seed 77917；每组训练使用相同的 96 个任务，而不是三组合计 288 个独立任务。
- 模型选择：初始化以及更新 4/8/12 时，在同一 32 个 validation case 的 `fixed_384` 和 `shock_train` 上评估；仅已训练 checkpoint 参与 best 选择，平局保留最早者。
- 后续质量表：7 种策略 × 4 条 schedule × 32 case = 896 次执行。full-cache 和启发式只计算一次。**每格 32 题，跨列复用相同题目；896 不是独立样本量。训练随机性只有 1 个 seed。**
- 评分：生成文本中提取的四位代码与 gold 相等，即 extracted-code EM。不是整段字符串完全匹配，也不是自然文本 QA 成绩；未使用最终 test。

本地重新加载下载包的 checkpoint 后，三运行审计全部通过，环境一致。评估逐条检查了 checkpoint hash、任务内容 hash、case/schedule 配对、scorer、容量与不复活约束。训练设置标签来自 `config.json`；历史 episode 中的 `regime` 字段未用于区分实际外部 schedule。

证据：[归档校验](../evidence/t2_colab_20261115/archive_manifest.json)、[本地 checkpoint 审计](../evidence/t2_colab_20261115/local_checkpoint_audit.json)、[完整性声明](../evidence/t2_colab_20261115/T2_PILOT_COMPLETE.json)。

## 2. 质量表：RL 没有稳定超过简单基线

每格是答对题数 / 32。early/late OOD 的最小/最大容量均为 192/576，低谷长度和累计 token 加权预算逐题完全相同；只有低谷时点移动。fixed 为恒定 384，训练冲击为 512→256→512。

| 策略 / 训练设置 | 固定 384 | 训练冲击 | 早期 OOD | 晚期 OOD |
|---|---:|---:|---:|---:|
| RL：fixed | 16/32（50.00%） | 18/32（56.25%） | 20/32（62.50%） | 12/32（37.50%） |
| RL：episode_random | 16/32（50.00%） | 18/32（56.25%） | 20/32（62.50%） | 12/32（37.50%） |
| RL：shock | 16/32（50.00%） | 18/32（56.25%） | 21/32（65.63%） | 12/32（37.50%） |
| sink + recent | 16/32（50.00%） | 19/32（59.38%） | 20/32（62.50%） | 12/32（37.50%） |
| K-norm | 15/32（46.88%） | 18/32（56.25%） | 18/32（56.25%） | 12/32（37.50%） |
| random | 14/32（43.75%） | 19/32（59.38%） | 17/32（53.13%） | 15/32（46.88%） |
| full-cache 参考 | 32/32（100%） | 32/32（100%） | 32/32（100%） | 32/32（100%） |

![Validation 质量表](../evidence/t2_colab_20261115/analysis/validation_table.png)

full-cache 在这些合成题上全部正确，说明此批任务具有可回答性，压缩后的损失值得研究；不能推出新题也有 100% 可回答率。full-cache 没有容量约束，不属于同预算排名，也不是严格数学性能上界。

shock 与 recent 在四条 schedule 上等权平均都为 67/128（52.34%）；这一平均仅用于描述，主要对比仍按事先协议计算。shock 在早期 OOD 多答对 1 题，在训练冲击少答对 1 题；晚期 OOD 中 random 比三个 RL 都多答对 3 题。不能仅挑选 shock 的最好一列宣称 RL 获胜，也不能据此宣称 random 普遍最佳。

逐题核对进一步发现：fixed 与 episode_random 的 **128/128 次生成文本完全相同**；shock 相对 episode_random 只有早期 OOD 的 `synthetic-v2-validation-000011` 改变了正误，该题从错误 `3706` 变为正确 `9336`。这支持“当前可观察行为差异很小”，不证明策略权重或淘汰动作完全相同；现有 trace 没有保存完整淘汰块身份。

## 3. 预先定义的主要效应：仅 1.56 个百分点

按每个 case 内对 early/late OOD 等权平均，再计算 shock − episode_random：

`[(65.625% + 37.5%) − (62.5% + 37.5%)] / 2 = +1.5625 pp`。

该差异来自 32 个 case 中 1 个 case 的单个时点改善。按 case 配对 bootstrap 10,000 次、分析 seed 601121，经验 2.5%–97.5% 分位为 **[0, 4.6875] pp**。

**该范围只是复用 validation 数据的描述性重采样范围，不能作为独立测试的 95% 置信保证。** 同一批 case 已参与 checkpoint 选择；它也不涵盖训练 seed 变化。不能因为下端为 0 宣称显著优势，不能因为整个经验范围小于预设 5 pp 就宣称等价，更不能把 fixed 和 episode_random 的零差值、退化 bootstrap 区间解释为总体等价。

当前合理表述为：“在单 seed、32 题 validation pilot 中，shock 训练相对 episode_random 的 OOD 平均提升为 1.56 pp，证据不足以支持稳定优势。”

## 4. 更明显的结果：冲击时点影响质量

| 策略 | early − late | 描述性 case-bootstrap 分位范围 |
|---|---:|---:|
| RL fixed | +25.00 pp | [9.38, 40.63] pp |
| RL episode_random | +25.00 pp | [9.38, 40.63] pp |
| RL shock | +28.13 pp | [12.50, 43.75] pp |
| recent | +25.00 pp | [9.38, 40.63] pp |
| K-norm | +18.75 pp | [6.25, 34.38] pp |
| random | +6.25 pp | [0, 15.63] pp |
| full-cache | 0 | [0, 0] pp |

![配对冲击时点差值](../evidence/t2_colab_20261115/analysis/timing_pilot.png)

这是在严格配对预算下出现的差异，说明**累计预算相同，不足以保证相同质量**。不过它是当前任务与策略的观察结果，不是对任意模型、任务的普遍规律；表中范围具有上一节相同的 validation 局限。

该现象也存在于 recent 和 K-norm，所以不能归因于 RL 学到了预算历史。shock 比 episode_random 的 early−late 差值额外大 3.125 pp，实际仍由同一题贡献；“时点敏感”与“shock 训练提高鲁棒性”是两个不同主张，当前只对前者有较强探索性信号。

按目标记录位置分四组，每组 8 个 case：

| 策略 / schedule | 记录 0–7 | 记录 8–15 | 记录 16–23 | 记录 24–31 |
|---|---:|---:|---:|---:|
| fixed / early | 0/8 | 4/8 | 8/8 | 8/8 |
| fixed / late | 0/8 | 0/8 | 4/8 | 8/8 |
| shock / early | 0/8 | 5/8 | 8/8 | 8/8 |
| shock / late | 0/8 | 0/8 | 4/8 | 8/8 |

中段事实受晚期冲击损害最明显，靠尾部事实全部正确。这与 recent 类保留偏好、晚期删除后缺少新文档填充的机制一致，但仍是机制推断；没有保存支撑事实逐 token 存活情况，不能断言具体删除了哪些答案。每个位置只有一个验证 case，位置与题目内容尚不能独立分离。

## 5. 学习分析：优化运行正常，学习增益有限

| 设置 | 训练成功次数 | 初始 ID validation | best ID validation | best update | 训练+选择验证+检查耗时 |
|---|---:|---:|---:|---:|---:|
| fixed | 41/96（42.71%） | 48.4375% | 53.125% | 8 | 542.84 秒 |
| episode_random | 39/96（40.63%） | 48.4375% | 53.125% | 4 | 526.84 秒 |
| shock | 48/96（50.00%） | 48.4375% | 53.125% | 8 | 514.93 秒 |

ID 分数平均两个 schedule，所以 48.4375%=31/64、53.125%=34/64；这些 64 次执行仍只有 32 个独立 case。三组 best 都比初始化提高 4.6875 pp，但来自同一选择集，缺少未训练控制器在全部 OOD schedule 上的配对结果，不能写成独立泛化收益。

![学习诊断](../evidence/t2_colab_20261115/analysis/learning_diagnostics.png)

三组均梯度有限，控制器参数 delta L2 分别 0.1253、0.1764、0.1957，checkpoint 重载 logits 一致，LLM 无梯度且参数 hash 未改变。这证明训练链路确实工作，不证明任务策略已经有效改善。12 次更新后 ID 分数没有进一步提高，也不足以判断收敛。

训练数据目标位置按 `episode_index mod 32` 循环；batch 8 对应连续位置区间。后部目标更容易保留，因此单 batch reward 从低到高的周期不能当作学习曲线。按覆盖全部 32 个位置的三个周期汇总：

| 设置 | episode 1–32 | episode 33–64 | episode 65–96 |
|---|---:|---:|---:|
| fixed | 40.63% | 37.50% | 50.00% |
| episode_random | 46.88% | 46.88% | 28.13% |
| shock | 50.00% | 56.25% | 43.75% |

没有一致的单调上升。每周期还使用不同题目、动作采样，episode_random 的容量分配也不同，因此该表是诊断，不能据最后一周期下降断言学习退化。

fixed 的平均动作熵从 3.06657 到 3.06640，shock 从 2.62633 到 2.62605，变化很小。不同设置候选动作数量不同，原始熵不可直接横比；没有逐决策归一化熵和 top-2 logit margin，不能断言均匀采样、确定性塌缩或是否实际利用容量变化特征。训练采样近似无差异而 greedy 排序不同，也可能发生；需要动作轨迹来区分。

任务在读完文档后才给查询，32 条记录结构对称，控制器看不到未来目标。这使语义筛选的可用信号可能有限，是收益弱的合理候选解释；并非已经证明的不可学习性。不要为了得到正结果改成 query-first 后仍称同一实验。

## 6. 工程与成本解释

- 无淘汰分块与完整前向 max JS 为 `2.034e-6`；压缩与同状态 mask max JS 为 `7.114e-6`，argmax 一致率均为 1。未来 token 扰动对被测前缀 JS 为 0，固定门槛未放宽。
- 物理 KV 诊断从 256 位置、28 MiB 缩至 94 位置、约 10.28 MiB，确认实际存储收缩；不等于主任务平均显存节省，不能拿该单例代替 T1 profiling。
- 三训练 token 加权平均容量分别 384、384、384.184，差约 0.048%，来自奇数文档长度离散效应；early/late 配对预算完全相同。
- 三组训练文档各 66,720 token；淘汰决策数分别 2,112、2,113、1,632。case/更新预算相同不代表动作数相同；shock 少约 22.7% 的动作，可能同时影响计算量与梯度统计。训练分布对比仍包括这些机制，不能解释为完全隔离了“纯历史信息”的因果效应。
- 三训练流程合计约 26.41 分钟，896 次后续评估记录合计约 20.48 分钟。均不包含全部启动、模型下载、归档及交互等待，不能当作部署吞吐。不同阶段设备状态及初始化成本尚未按 T1 规范控制。
- full-cache 每题更快也不能据此否定压缩在长上下文上的价值；此处短文档约 695 token，Python 循环与物理拷贝成本可能主导。主任务的 peak memory、策略/compaction 分项开销仍需正式测量。

## 7. 进入主实验前的决策

建议继续项目，但**先完成学习信号诊断，再启动九次大规模训练**。不必重跑已归档的这三次 pilot。

1. **T2 优先：补未训练控制器与 position-only 对照。** 在开发/validation 数据上配对四条 schedule，保存完整淘汰块、支撑位置存活、归一化动作熵与排序 margin；检查是否只是近似 recent 的位置排序。容量变化特征的作用不能从三组参数 delta 推断。
2. **T2/T1：用共同预算检查训练长度。** 若提高 episode/更新数或调整学习率，三设置同步，事先记录规则及全部尝试。正式比较保留三 seed，避免只把 shock 训练更久。当前日志不足以选择新超参数或判断收敛。
3. **T3：扩展位置分层 validation 与自然任务。** 每个位置增加多个独立内容 case，接入约定的自然文本任务，验证评分与 full-cache 可回答性；random 加多个动作 seed 后在 case 内平均。不得按测试集表现筛题或调参。
4. **T1/T3：冻结运行队列与统计精度。** 实测正式训练长度、验证频率、最终测试/自然任务耗时和分项成本，留重试余量；按预设 5 pp 目标和保守不一致率确定测试样本量。不能用当前仅一个差异 case 的经验方差乐观压低样本量。

以审稿标准判断：工程可行性有合格证据；训练分布影响和 RL 优势目前证据弱；冲击时点敏感性具有值得验证的信号；外部有效性与系统收益仍未完成。可以形成真实的课程项目 pilot 与负结果分析，尚不足以支持顶会级算法优势主张。最终主实验即使继续得到零收益，也应保留并如实解释。

## 8. 复算与证据

质量表、主要配对差值及 bootstrap：

```bash
.venv-mps/bin/python scripts/t2_analyze_pilot.py --root results/t2_colab_M2_20261115 --output results/t2_colab_M2_analysis_recheck
```

学习曲线、逐题不一致与位置分层：

```bash
.venv-mps/bin/python evidence/t2_colab_20261115/analyze_learning_and_pairs.py --root results/t2_colab_M2_20261115 --output results/t2_colab_learning_recheck
```

输出目录使用新名字；上述命令仅分析已保存输出，不启动模型训练。归档内全部原始逐题日志和 checkpoint 保留不变。

可直接查看：[质量表 CSV](../evidence/t2_colab_20261115/analysis/validation_table.csv)、[主要分析 JSON](../evidence/t2_colab_20261115/analysis/pilot_analysis.json)、[学习及配对诊断 JSON](../evidence/t2_colab_20261115/analysis/learning_and_pairs.json)、[归档校验记录](../evidence/t2_colab_20261115/archive_manifest.json)。
