# T2 组内基线与代理奖励训练器复审 · 2026-12-03

本次基于当前 T1/main `3f51d7c`、T2 `dc31523`、T3-taskP `bcdc9b5` 完成代码优化、CPU验证与判定标准修订。
保留作者 canonical T2；已在 T2 中合入 T3 的严格校验和发布数据，不更换为另一套训练算法。
新训练器标识为 **`group-loo-prefix-v3.1`**，推理格式仍兼容 `t2-t3-prefix-v3`。

- [当前判定标准](T2_V3_ACCEPTANCE.md)
- [CPU / GPU运行手册](T2_V3_RUNBOOK.md)
- [本轮证据与复现材料](../evidence/t2v3_review_20261203/)

## 当前 T3 证据改变了哪些判断

T3 已响应12/2审查，增加了严格validator、256 train/24 validation输入与标签、独立Task P数据交接命令。
旧审查中“没有build/freeze入口、gold可错、空query可过”的情况已由其实际提交修正。
本次进一步要求fixture通道显式授权、辅助权重有限，并让真实训练直接核对T3发布的bank。

T3历史BF16/RTX4060 Laptop验证：full cache 24/24；216受限episode；被问证据保留时93/94正确，删除时0/122。
其执行时为dirty工作区，但记录的5个源文件hash均与提交bcdc9b5一致。
本次重新用发布标签评分保存的240条prediction，全部与记录EM一致；没有新跑Qwen或GPU。
该历史材料并未绑定当前训练器所有依赖/执行参数，不替代本版数值gate。

等权/分层proxy与EM的描述性r分别是0.2196604/0.2208837。
按位置层、整case保持全部方法/schedule配对，bootstrap10,000次，
weighted−equal相关性差的95%区间为 **[-0.13695,0.15238]**，点估计0.00122。
这是条件于这批baseline/schedule的校准，不是learned policy效果或final推断。

据此保留已经声明的等权奖励v1，不因约0.001的差别换奖励，也不调整lr、β、G或训练规模。
选择理由记录在 [proxy_decision.json](../configs/t2/v3_bf16/proxy_decision.json)。
分层权重仅保留为辅助诊断，不能当作当前条件采样下的精确概率证明。

## 发现、修复与对应检查

| 发现 | 本轮处理 | 验证 |
|---|---|---|
| 原训练器整批保留32条轨迹图 | 每组`L_g/B`反传，B组后才裁剪和step | 与整批目标梯度在FP32容差内一致；正式8×4结构也做CPU检查 |
| 回报可能在未来改动中混入别组或自标准化 | 抽出独立LOO objective；return detach，不除组std | 期望梯度枚举、跨题offset、常数组与正对照 |
| 摘要只报总loss，难分辨熵正则在动还是reward在学 | 拆分policy/entropy loss、零优势组、裁剪后norm和step计数 | 恒定reward时policy loss=0；每批step恰好一次 |
| resume仅读最新PT，先前commit改动可能遗漏 | 每update PT+原子journal提交，恢复核对所有SHA | 任意已提交update损坏均拒绝 |
| PT写完而日志没提交时可能误计完成 | journal为commit点；未提交PT隔离后重放 | 故障注入后与完整训练权重逐位一致、无重复episode |
| 验证失败发生在step后，内存状态已改变 | 未提交更新不复用，从旧journal恢复optimizer/RNG | 失败后恢复与完整训练逐位一致 |
| 并发resume会竞争输出；完整run可能被覆盖重建 | 采用T1式互斥锁；完成后只核验返回 | 活跃锁被保护；完整run文件字节不变；损坏不被掩盖 |
| 数据/运行身份与位置分区未在reward前核对 | 校验case/split/schedule、保护位置、容量trace、kept/deleted分区及无query/generation | 坏rollout在进入reward/commit前拒绝 |
| 仅凭identity标签可能误标精度/冻结状态 | 检查实际模型dtype、eval模式、无梯度；记录TF32/确定性/CPU与CUDA RNG | 错标dtype、train模式、执行参数变化均拒绝 |
| 真实训练仍自行隐式生成Task P bank | 读取T3发布数据，核对hash/count/tokenizer/seed回放并绑定数据来源 | 发布bank与生成器一致；清单损坏必拒绝 |
| diagnose信任integrity和手写summary | 先完整run语义审计，再从prediction/positions重算EM与proxy | 伪改分数、重复行、summary增益、重新hash的坏日志均拒绝 |
| freeze只重用summary中的pass | hash绑定episode与checkpoint，freeze独立重算配对摘要 | CPU始终pending；摘要不能直接放行 |
| 对照交接只有best | index附initial/final路径和SHA；旧推理loader保持 | T1/T3加载、前缀、答案、hash、random约定保持一致 |

## CPU 实际执行

完整suite：**152 passed，1 skipped，2 deselected，26.71秒**；见`verification.json`与`pytest.xml`。
包含原T1/T2/T3回归、新故障注入、发布数据检查和真实8×4组形状；
一个原始SQuAD生成测试因未下载源文件skip，两个会生成final题的继承测试deselect。

额外在本地pinned tokenizer + 显式非LLM张量后端上执行：

1. 主CPU run先完成1个update，结束进程，再通过CLI resume到4个update。
2. 另一独立目录完整运行作对照，策略权重与恢复run逐位一致。
3. `verify-run`核对journal、所有文件、case分组/reward/validation语义。
4. 22条配对模拟验证episode，重算诊断与hash；机器结论仍为pending。

| 主CPU run指标 | 实测 |
|---|---:|
| 独立context / case-group / rollout | 8 / 8 / 32 |
| 更新 / optimizer step / 已核对journal提交 | 4 / 4 / 4 |
| controller变化L2 | 0.3675508554 |
| 梯度有限、冻结参数/hash、投影、reload logits | 全通过 |
| 训练query policy call / query eviction / 生成token | 0 / 0 / 0 |
| 非常数reward组比例 | 1.0 |
| nominal容量 / realized occupancy | 448 / 364 |
| 归一化熵，update1→4 | 0.995006→0.955108 |
| initial/best validation EM | 0/0；模拟器输出，无Qwen质量含义 |
| real_model / 新GPU训练完成数 | false / 0 |

对照CPU run也有32条轨迹；不是额外独立问题或新的policy seed。正式8×4规模的单更新测试也只算工程检查。
新旧反传次序允许浮点累加差异，不要求新旧完整训练权重逐位一致；同一新版的完整/恢复权重则必须逐位一致。
图保留上限由结构从正式批32条降至4条，不等于已测得8倍GPU显存下降；CUDA系统收益仍需T1实测。

CPU二进制/完整本地状态位于 `results/t2v3_cpu_20261203_final/`，不发布为正式九个checkpoint。
证据包保留紧凑日志、原执行manifest/journal、来源和测试结果；原始model/PDF和大文件不加入本次提交。

## 判定与尚未完成的实验

[判定标准](T2_V3_ACCEPTANCE.md)将三层分开：

- **CPU工程通过：** 估计器/梯度、数据与prefix边界、冻结和精度、崩溃恢复、文件/诊断篡改测试全部通过。
- **真实GPU pilot准入：** 当前代码/精度/执行设置fresh gate；24题配对；full cache≥90%；非恒定reward组≥20%；
  best比同初始化和最强受限基线各≥5pp；proxy校准r≥0.20；两个pilot都符合才自动冻结15个作业。
- **研究主张：** final前冻结primary/seed/数据与统计；配对区间/多重校正、initial与重训消融、Task U等效判定、自然任务和成本测量。

真实v3.1 pilot仍0/2、main0/9、投影特征消融0/3，未打开final。
T3的历史240条BF16验证与本轮CPU工作均不能充作T2训练结果。
T1接续应使用新目录与当前fresh gate；T3还须核对Task P slot执行、oracle/真正位置基线、Task U版本及最终分析。
本次不将T2.4/T2.5或完整M3勾选为实验完成。
