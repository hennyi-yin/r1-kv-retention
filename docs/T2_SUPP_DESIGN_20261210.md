# T2补充实验：三个比较、训练矩阵、特征探针及功效／预算 · 2026-12-10

**本轮设计任务完成：3个主要比较、8个配对seed、192道新保留题、20组新增训练。**
真实BF16特征探针已执行，功效／预算已计算；新增训练未启动，补充final未生成／打开。
问题是在原final结果已知后提出、在补充final打开前锁定。原实验及负结果保持完整。

## 1. 三个比较与分析口径

| 比较 | a − b | 正向主张 |
|---|---|---|
| C1 | shock full − fixed full | 在固定新suite上优于fixed训练 |
| C2 | shock full − episode_random full | 在该suite上优于episode_random训练 |
| C3 | shock full − shock projection-masked | 16维投影在该suite上有增量策略收益 |

C1、C2均获支持才称shock优于两种训练对照。C3单独决定投影收益是否获支持。
使用[T3六条规则生成轨迹](T3_SUPP_PROTOCOL.md)，固定等权1/6；不按表现选择或删除轨迹。
名义累计预算均为458752，实际驻留不同但同轨迹对各策略相同；逐轨迹结果全部展示。

先在每case内平均六轨迹EM差，再对192个case平均，得到每seed的一个配对差值。
主检验为**穷举256种seed级符号翻转，双侧、三项共同Holm家族α=0.05**，假设各零假设下seed内a/b可交换。
最小双侧p为2/256=0.0078125；不把case、block、轨迹或rollout当独立训练seed。
主推断范围是固定测试suite条件下的训练seed不确定性，正向且Holm p<0.05才支持相应benchmark主张。

另报10,000次配对交叉bootstrap：独立重采样seed轴和位置分层case轴，所有方法保持共同抽样，六轨迹不重采样。
推广到Task P case分布还要求该区间下界>0；只有8seed，区间仍为近似，不承诺严格覆盖保证。
未显著不等于等效。分轨迹、保留率、成本和probe为描述性，不用于挽救失败的主要比较。
机器规范及实现：[analysis_spec.json](../artifacts/t2_supp_20261210/analysis_spec.json)、[t2_supp_stats.py](../tools/t2_supp_stats.py)。
交叉依赖重采样参考[Owen与Eckles](https://arxiv.org/abs/1106.2125)；有限RL运行次数的局限参考
[Agarwal等](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)。

## 2. 确定的矩阵与执行边界

| 配置 | 原有／复用 | 新增 | 总seed |
|---|---:|---:|---:|
| fixed full | 3 | 5 | 8 |
| episode_random full | 3 | 5 | 8 |
| shock full | 3 | 5 | 8 |
| shock projection-masked | 3 | 5 | 8 |
| 合计 | 12 | 20 | 32 |

原seed为7917、15511、29009，复用#17验收的12份best，不含U control或pilot。
新seed为**90518592、260995943、2028297465、1833216338、980189404**，由实验ID和序号的SHA256导出，无质量筛选；action seed=policy seed+70000。
训练器、等权proxy、LLM revision、BF16、25维输入、投影mask、超参数与原实现不变。
每组48更新×8组×4轨迹；20新run共960更新、30,720轨迹。
保留原256题训练bank、24题ID-validation及每8更新一次的fixed_448/id_shock选择规则，精确平局取最早已训练checkpoint。
96道补充development题不参与训练、checkpoint或轨迹选择。同seed共享初始化和case顺序。
消融仅屏蔽16维投影，仍保留K/V RMS，不称为“完全无内容”。

完整矩阵：[training_matrix.json](../artifacts/t2_supp_20261210/training_matrix.json)及[CSV](../artifacts/t2_supp_20261210/training_matrix.csv)。
20新配置在`configs/t2/supp_20261210/`。按完整seed块执行四配置，保留失败／恢复；不能按结果删seed。
缺run时不得认证8-seed完整结论，也不能以已完成／高分seed替代。

原15-job freeze不授权新20-job。新入口保持原CUDA trainer不变，额外绑定矩阵、父freeze、分析spec、gate、wrapper和数据：

```bash
# T1在原匹配CUDA/BF16环境核验gate后，创建独立训练freeze：
python tools/t2_supp_train.py bind-gate --gate MATCHING_GATE --output results/supp_training_freeze.json
# 遍历矩阵中origin=new_training的20项；每项独立输出目录：
python tools/t2_supp_train.py train --freeze results/supp_training_freeze.json --gate MATCHING_GATE \
  --config CONFIG_PATH --model-dir PINNED_MODEL_DIR --output UNIQUE_RUN_DIRECTORY
```

模型加载前拒绝陈旧配置／spec／代码／数据；正式backend再次核对真实CUDA、数值设置和模型资产。
新旧训练GPU、PyTorch、Transformers须一致。此处完成静态绑定及拒绝路径测试，**未冒充新CUDA开训验收**。
完成后仍须`verify_run(require_current=True)`并向T3交付32项对齐索引。

## 3. 实际特征探针结果

同一锁定Qwen3-1.7B资产，**BF16、Apple MPS**；projection取已验收原checkpoint，FP32归约使用原特征函数。
256 train／96独立development context，共20,416个非header、非protected块；只输入prefix，query token=0，模型参数hash前后一致。
标签只用于probe拟合／评分，不传入特征函数或保留策略。scaler与固定C=1线性logistic probe只拟合train，无层／维度／超参数搜索。
这是**共同无删除1024-token prefix参考态**，不是在线淘汰候选状态或策略EM。

| 特征 | 平均context AUC | Balanced accuracy |
|---|---:|---:|
| 结构 | 0.4902 | 0.4850 |
| RMS＋结构 | 0.9263 | 0.8592 |
| 仅投影 | 0.8506 | 0.7595 |
| 完整 | **0.9789** | **0.9278** |
| RMS＋context内打乱投影 | 0.9257 | 0.8600 |

完整−RMS/结构：AUC **+0.05260，context配对95%区间[+0.04407,+0.06145]**；balanced accuracy +0.06853，区间[+0.05406,+0.08335]。
该probe区间条件于固定训练bank和已拟合分类器，不是跨RL训练seed的收益区间。
描述性结果显示：在此参考态与固定拟合下，加入投影后的 held-out AUC 更高；尚未给出“条件于 RMS／结构的增量信息”的校准显著性检验。不能直接声称策略利用了它或EM提高，也不推翻原策略消融负结果。

保留全部负对照：单次仅打乱训练标签仍得AUC0.7675、log-loss接近均匀，因此不把它当校准零分布。
额外199次将训练／开发标签分别在context内置换，并重新拟合两种嵌套probe：完整probe null平均AUC **0.4992**；
保留的 **0.005=(0+1)/(199+1)** 仅标为**全局标签零假设下的 Monte Carlo 诊断**（最小分辨率1/200），不是精确p或p=0。
它使用完整−RMS／结构的 AUC 差作为统计量，但标签置换同时破坏了原有 RMS／结构信号，因此**不是条件于该基线的投影增量检验，也不据此声称增量显著**。
原始199条记录、所有拟合系数、逐context分数、观察到的AUC增量及固定拟合下的描述性bootstrap区间均保留；本次仅更正统计解释，没有重训或新增探针实验。
两次独立BF16提取的特征数组完全一致。
MPS与CUDA不做字节等同假设；推广到执行机器时可同脚本CUDA复核并保留其自身结果。

![真实BF16特征探针](../artifacts/t2_supp_20261210/probe_auc.png)

原始特征、probe系数、逐context分数、全部置换记录：[probe.json](../artifacts/t2_supp_20261210/probe.json)、[probe_features.npz](../artifacts/t2_supp_20261210/probe_features.npz)。

## 4. 功效检查与题数决定

这是**设计敏感性模拟，尚未在新轨迹实测策略方差**。每情景10,000次模拟，实际使用同一穷举符号翻转及Holm。
假设配对seed差异SD为3／5／10pp、case交互SD20pp，shared-shock对比相关约0.5；假设真实增益3／5／10pp。
全零情景模拟家族错误率4.13%–4.71%。这些是seed主检验的规划概率，额外交叉case区间门槛可进一步降低支持概率。

| 题数 | seed差异SD | 三项真实增益假设 | 单项检出约值 | 两项shock均支持 | 三项全支持 |
|---|---:|---:|---:|---:|---:|
| 192 | 3pp | 5pp | 88% | 83.5% | 81.3% |
| 192 | 5pp | 5pp | 47% | 34.9% | 30.4% |
| 384 | 5pp | 5pp | 48% | 36.2% | 31.9% |
| 192 | 10pp | 5pp | 11% | 4.9% | 3.4% |
| 192 | 5pp | 10pp | 99% | 98.0% | 97.5% |

**8seed不保证对5pp收益有80%功效。** SD5pp情景增加到384题改善很小，训练seed不确定性占主导。
结合截止／预算固定**192题**，保留384敏感性表，不看补充final后扩样。无显著结果须报告区间／检测能力，不宣称等效或无效。

![规划模拟而非策略结果](../artifacts/t2_supp_20261210/power_sensitivity.png)

全部假设及30情景：[power.json](../artifacts/t2_supp_20261210/power.json)。

## 5. 预算与后续责任

使用#17正式时间戳，首个恢复中的shock不作为完整run速度样本。完整main中位35.72分钟，消融22.63分钟；原final平均0.925秒/job。

| 方案 | 新训练 | final jobs | final评估 | 含可选dev及25%余量 | 慢速情景含余量 |
|---|---:|---:|---:|---:|---:|
| **192题（确定）** | 10.81h | 41,664 | 10.71h | **29.89 GPU-h** | **44.87 GPU-h** |
| 384题（敏感性） | 10.81h | 83,328 | 21.41h | 43.27 GPU-h | 63.68 GPU-h |

每题六轨迹×(32 policy＋4 heuristic)及一次full cache；不加入U/QA或额外initial，不重复计full cache。
可选dev最多9,312 jobs。慢速情景采用完整run p90和1.3秒/job；非独占GPU，预测不是硬上界。
计划上限50 GPU小时不是已购买／预订资源。12/14停止新增计算、12/15验收和论文、12/16提交。

- **T2本轮完成：**此规范、矩阵／新配置、真实探针、功效／预算、CPU拒绝路径测试。
- **T1待做：**目标机gate绑定／核验、执行20组、严格审计及索引交付。
- **T3待做：**接受本口径后一次冻结192题final；补充新轨迹／32槽位runner及此分析接口接入，先过development smoke。
- **共同限制：**final不能先跑后选；run不完整时保留原论文，不筛选高分seed补齐结论。

整合main与T3数据分支后，完整CPU测试270项通过（无skip/deselect）；唯一warning为预期duplicate-ZIP故障注入。

## 6. 复现与证据

```bash
python tools/t2_supp_design.py prepare
python tools/t2_supp_design.py power
python tools/t2_supp_design.py budget
python tools/t2_supp_probe.py fit --features artifacts/t2_supp_20261210/probe_features.npz --output results/probe_replay.json
python tools/t2_supp_report.py
```

真实模型提取命令为`tools/t2_supp_probe.py extract --model-dir PINNED_MODEL --device mps|cuda --output FEATURES.npz`。
receipt记录设备、精度、模型参数／资产／projection／源码hash及数据隔离；[执行证据](../evidence/t2_supp_20261210/receipt.json)。
