# T2 v3.1：组内训练器与实验判定标准

更新：2026-12-06（America/New_York）；补充决策/冻结引用，12/3的学习门槛与统计规则保持。
适用训练器：`group-loo-prefix-v3.1`；推理 checkpoint schema 仍为 `t2-t3-prefix-v3`。
本文件替代12/2开发版的当前验收标准；历史实验报告和证据保留原样。

## 当前依赖与已知证据

沿用作者 canonical T2 `02b0f0d`→prefix-v2→v3，不采用撤回的另一套 T2。
本次以 T1/main `3f51d7c`、T2 `dc31523`、T3-taskP `bcdc9b5` 为依据，已把 T3 的修复合入 T2。
T3 已提供严格 Task P validator、256 train/24 validation 数据清单、独立 build/freeze/materialize/matrix 入口。
“Task P 没有数据交接入口”的12/2审查结论已经过时。

T3 提交的 BF16/RTX4060 Laptop 验证共240个 episode：full cache 24/24，216个受限 episode；
等权/分层 proxy 与 EM 的描述性相关性分别为0.2196604/0.2208837。
被问证据保留时答对93/94，删除时0/122。这是已提交的历史真实模型验证，不是本轮 CPU 模拟结果。
虽然执行时工作区为 dirty，记录的5个源文件哈希均与 `bcdc9b5` 匹配；它没有覆盖当前训练器的完整依赖与执行设置。
因此可引用其任务可答性结果，不能将其当作本版训练器的 fresh gate 或真实训练完成证据。

## 奖励与基线决定

继续使用已声明的 `all-askable-spans-full-survival-v1`：

\[
 r_i=|S|^{-1}\sum_{(a,b)\in S}\mathbf1[\{a,\ldots,b-1\}\subseteq K_i].
\]

Task P：全部八个 ACTIVE code span，步长1/8；Task U：作者原任务的全部32个 code span，步长1/32。
不读取未来被问记录来挑选奖励 span，不根据本次相关性约0.001的差异改换奖励。
对24个case按位置层成簇配对bootstrap10,000次，weighted−equal相关性差的95%区间为[-0.13695,0.15238]；
仅用于描述这批baseline/schedule的校准不确定性，不是学习策略或final的统计证据。
决定记录在 `configs/t2/v3_bf16/proxy_decision.json`，实际运行由配置中的 reward version 和 config hash 约束。
`askable_weights` 保留给 T3 辅助诊断；它是均衡非空位置层的一种重加权规则，不能当成当前按指定层拒绝采样的严格条件概率证明。

该奖励是有标签的代理目标，不是真实 EM，也不承诺对真实问答概率无偏。
策略只看当前驻留 K/V、原始位置和容量状态；labels、问题、gold、askable metadata 不进入 actor。
训练在 prefix freeze 停止，不输入 query，不生成答案。只有验证/最终评估生成答案并按严格四位 ASCII 数字评分。

同 case、同 schedule、同一更新前参数采样 G=4 次。使用留一法：

\[
 b_{-i}=(G-1)^{-1}\sum_{j\ne i}r_j,\quad A_i=r_i-b_{-i}.
\]

A detach，不除以本组标准差，不用跨题 EMA、PPO clipping 或旧样本重用。
LOO 的无偏性质针对终端代理 reward 的 score-function 部分，前提是同组独立采样、更新前参数相同。
它不证明对 EM 无偏，也不把状态访问分布上的熵正则当作完整无偏策略梯度。
基线形式参考 [Ahmadian et al., RLOO §2.3](https://arxiv.org/html/2402.14740v2)；本项目另做期望梯度枚举，不外推该文的RLHF性能结论。

\[
 L=B^{-1}\sum_{g=1}^B\{-G^{-1}\sum_i A_{gi}\sum_t\log\pi(a_{git}|s_{git})-\beta\bar H_g\}.
\]

每组计算完成就对 `L_g/B` 反传并释放图；所有 B=8 组完成后只裁剪一次、Adam step一次。
相对保留32条轨迹图的实现，最多同时构建4条轨迹的图；目标权重不变。
CPU 测试验证梯度在 FP32 容差内一致；不声称 CUDA 参数逐位一致或已测得 GPU 峰值显存下降。
lr=0.003、β=0.003、clip=1.0、25→64→1网络、温度、投影seed及训练规模均不变。

## 数据、版本与恢复边界

真实 Task P 训练读取 T3 已提交 bank，检查 inputs/labels hash、case count/order、tokenizer、generator source、
全部 pair 的 seed 回放。checkpoint 同时绑定数据文件/manifest/decisions哈希；CPU fixture 数据单独标记。
fixture 的简化 validator 需显式 `allow_fixture=True`，真实训练不允许凭一个伪装的 prompt version 走该通道。
Task U 继续使用作者原32-record生成器及严格回放，不能用 T3 旧 syn-v1 数据替代。

checkpoint 记录当前 source、backend、model/数据/config hash、执行设置（TF32、确定性开关等）、
optimizer、action RNG、CPU/CUDA RNG、projection和temperature。LLM 必须 `.eval()`、无梯度，controller保持FP32。
T1/T3 source manifest 已覆盖新训练器及 T1 存储依赖。

每 run 只有一个写入者。PT 文件先落盘，`journal.json` 原子替换才是 update 提交点。
恢复先核对 initial 和**所有**已提交 update 的 SHA256，再恢复 optimizer/RNG。
仅有PT、尚未进入 journal 的文件移入 recovery_orphans 后重放；`.tmp`不算提交。
正常异常释放锁；硬进程退出留下的锁须在确认旧进程结束后处理，不自动夺锁。
这是已验证的本地进程中断恢复，不承诺所有网络文件系统上的断电事务语义。

完整 run 的 resume 只核验并返回，不重写已有结果；任一关键文件损坏即拒绝，不覆盖修复以掩盖损坏。
旧 v3权重仍可加载推理，但无新journal或来源不符的目录不能续训/冒充v3.1结果；旧实验不能重命名为新版本。

## CPU 工程验收（全部为硬条件）

| 检查 | 判定 |
|---|---|
| LOO | 期望梯度枚举通过；return detach；常数组优势为零；不混用不同题的 baseline |
| 分组反传 | 与完整批次目标梯度一致（FP32 atol1e-7、rtol1e-6）；每更新恰好一个 optimizer step |
| 真实输入与奖励 | T3清单/hash/tokenizer/seed回放一致；全8/32 span；坏位置、重复位置、非法labels拒绝 |
| prefix 边界 | query call/eviction、生成及写入token均0；kept/deleted分区完整、保护位置和容量trace正确 |
| 梯度/模型 | 有限梯度和参数；裁剪后norm≤1+1e-5；冻结LLM无梯度且hash不变；投影不变 |
| 恢复 | 中断与完整运行参数逐位相同；验证失败/提交点前崩溃可重放，无重复 episode |
| 损坏与并发 | 任意已提交update或完成文件被改即拒绝；已有锁不被覆盖；恢复不改变完整run文件 |
| checkpoint选择 | 仅生成式validation EM；平分取最早已验证训练checkpoint；initial单独对照 |
| 诊断可信度 | 原始prediction、positions重新计算EM/proxy；摘要、分数、覆盖或hash被改必须拒绝 |
| T1/T3接续 | loader/精度、prefix/answer/hash/randomseed一致；index含best/initial/final hash与路径 |
| 数据隔离 | 不生成final；CPU/mock不能填真实main矩阵、不能批准GPU训练 |

还运行显式可观察内容的两动作正对照（目标动作概率>0.95）。这是估计器测试，不是 Qwen Task P 结果。
CPU精确恢复不自动保证CUDA重跑确定性；T1须在实际GPU/精度上验证恢复与容差，固定记录执行设置。

## GPU pilot 准入与开发 go/no-go

先在当前源码和统一精度重跑数值gate：max JS<0.001、argmax agreement≥0.95、真实storage减少、不可恢复删除，
并验证 T2/T3 的 Task P prefix/答案一致。gate绑定代码、模型、执行设置；FP32检查不能标作BF16数值通过。
如BF16失败，只能排查或另行冻结全FP16矩阵，不能放宽阈值或混精度比较。

pilot保持 Task P fixed/shock 各一个seed、各12updates×8case×4rollout=384轨迹。
24题（位置层8/8/8），仅fixed_448/id_shock做checkpoint选择；early/late不参与选checkpoint或换proxy。
T3既有early/late描述性校准不能用于挑选最有利的训练设置。

每个pilot同时满足：

| 项目 | 阈值 |
|---|---|
| 当前实际精度gate、冻结模型、有限梯度 | 全部pass |
| 本次真实full-cache validation EM | ≥0.90 |
| 非常数reward组比例 | ≥0.20 |
| 训练query policy calls / query evictions / generated tokens | 全部0 |
| 配对case覆盖 | 24个validation case；ID两schedule完整；基线共用一次结果 |
| best相对同初始化initial的validation EM | ≥+5pp |
| best相对validation最强受限基线EM | ≥+5pp |
| proxy与真实EM校准 | 已检查，描述性pooled Pearson≥0.20；另报policy-only和分方法/schedule相关性 |

这里是开发阈值，不是显著性证明；熵下降或参数有变化不足以证明学习。
若全组优势为零，只可能有熵正则在更新，必须从分开的policy/entropy loss与计数看出来。
同题/方法/schedule重复行不当作独立样本；相对initial/最强基线的增益保留逐case配对记录。

`freeze`须重新核验run文件和journal、diagnostic原始episode SHA，并从prediction/positions重算摘要。
仅手写一个“pass”或改summary数字不能生成正式训练许可。
两pilot都通过才能自动冻结9 main+3投影特征消融+3 Task U对照；CPU数据永远pending。
原开发决策点为12/5中午；真实pilot于12/6提交，T2同日记录继续决定，见[决策与冻结记录](T2_V31_FREEZE_20261206.md)。
该延期明确保留，不倒填签发时间，不以final结果倒推调整。
没有信号则保留负结果并停止无限调参。

## 正式矩阵与研究结论

main：Task P三训练设置×3seed；投影特征消融：P shock×3seed；对照：U fixed×3seed。
每run48updates×8case×4=1,536轨迹，256个context、384次case-group visit；不是1,536个独立问题。
三设置名义平均容量448（random的低/高为1:3）；另报实际occupancy，不能混作名义预算。

**评估矩阵完整性：** 按 [运行手册的第6步口径](T2_V3_RUNBOOK.md#评估设置口径表格第6步)，
每个受限方法/适用policy slot必须覆盖同一批case上的5种轨迹：
`fixed_256`、`fixed_448`、`fixed_512`、`early_drop`、`late_drop`，与T3 `TEST_SCHEDULES`完全一致。
这是3个固定容量加2种动态轨迹，不是“4档预算”或5个不同固定容量。
early/late的低谷长度、极值和名义累计预算须匹配；其平均名义容量均为448，与`fixed_448`相同，
但实际驻留量须另报。`id_shock`不加入正式测试矩阵；full-cache/closed-book单列，不重复计作受限schedule。
缺失或重复的case/method/slot/schedule单元不能作为完整矩阵通过验收；early/late不得用于checkpoint选择。

primary预声明为Task P shock在early/late上的case内平均EM。fixed、random、单schedule、换词为secondary。

1. 对validation预选的最强受限基线给出配对差值95%bootstrap CI，下界>0才支持该优越性主张。
   若声称优于所有或final事后最强基线，须对全部baseline对比做同时区间/多重校正。
2. 对同seed initial及重新训练的投影特征消融做配对比较；三个机制对比的强联合主张采用Holm、家族α=0.05。
   `content_features=false`仍有K/V RMS，应称“移除投影特征”，不能称完全无内容的纯位置控制。
3. case内平均3seed后，按位置层整case resample10,000次（RNG20261124），early/late/方法/seed保持配对。
   另报每seed效应与均值/SD；case CI条件于这3seed，不外推训练seed总体。SQuAD按文章整簇抽样。
4. Task U等效须预定±5pp margin，配对95%CI全部落入才称等效；仅跨零是不确定，样本量须估算功效。
5. oracle读取标签，为特权参考；full cache为不受限参考，均不是EM数学上界。
   仍需真正的位置控制；recent别名不能覆盖位置学习基线。
6. T3数据freeze/matrix已实现，不等于所有方法和执行runner都已完备；oracle/位置方法、TaskP slot执行、
   Task U版本、自然任务与正式统计须T1/T3交叉验收。只允许重试基础设施失败的缺失单元，不能换seed或择题。
7. T1重测相同输入/schedule上的KV、峰值/临时workspace、选择/compaction/总耗时；不能从CPU结构优化宣称GPU提速。

12/3复审时真实v3.1 pilot为0/2；12/6 T1已提交fixed/shock两组真实pilot，T2复核与训练冻结见
[12/6记录](T2_V31_FREEZE_20261206.md)。正式main仍为0/9，投影特征消融0/3；原capacity-history消融也未新增。
这些门槛全部独立于“完整项目M3已经完成”的判断。
