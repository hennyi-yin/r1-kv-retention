# T1 / T2 / T3 三天实验执行计划 · 12/6—12/8

日期采用America/New_York；D1=2026-12-06、D2=12-07、D3=12-08。
基线代码为已合并的main `184f672787c3b868eea507ad07592b0ee24cf69b`。
目标是完成既定实验与可复现报告；三天可行性需D1按实际GPU速度核算，不把旧pilot耗时当作完成保证。

## 当前起点

- #10→#9→#12已经合并；#9已从依赖分支改为main并解除draft。
- 182个集成测试通过；T1工程证据与T2完整训练freeze重放通过。见[代码审查与证据](CODE_REVIEW_20261206.md)。
- 两个真实v3.1 pilot通过、T2决定继续；**15个正式训练作业与v3 final尚未由本次工作启动**。
- T3已有P/U数据与baseline校准、QA可答性复核；当前final runner仍沿用M2元数据与9-main限制，必须先补齐。

执行主链：**T3 runner补齐 → 三方validation验收 → T1/T2复验训练freeze → T1正式训练 → T2逐stage验收 → 绑定最终checkpoint清单 → T1执行/T3审计评分 → 三方并行分析 → 复现与报告冻结**。

## D1：接通执行链并放行训练（12/6）

下列三列可以立即并行；汇合前不能启动15个正式作业。

| 顺序/负责人 | 要做的具体工作 | 完成标准/交付物 |
|---|---|---|
| A1 · T3，关键路径 | 提供v3 runner/adapter：兼容P/U/QA清单及各自freeze/manifest；解析main9、ablation3、control3、initial3；接position_prior和oracle；初始化执行与统计角色分开 | 一条可复现的v3 preflight命令；slot/inputs格式匹配；CPU覆盖所有角色；final模式仍拒绝pilot/mock/错hash/错精度 |
| A2 · T2，与A1并行 | 给T3正式checkpoint索引契约与占位fixture；审查stage/regime/seed/SHA及允许的训练任务→评估任务映射；准备逐run与逐stage审计模板 | main/ablation/control三类索引都能验收；3个共享初始化优先取各seed的shock run `initial.pt`，保留真实身份，以匹配`untrained:main:shock`分析对照 |
| A3 · T1，与A1并行 | 固定原BF16 CUDA/模型环境、存储与输出目录；准备15作业队列、备份及失败恢复；用现有pilot在拟执行环境验证真实checkpoint能加载 | GPU/OS/Torch/模型revision/执行设置有记录；投影逐位校验成功；不混用旧v2或另一精度结果 |
| A4 · T1执行，T2/T3共同验收；依赖A1–A3 | 用已发布validation覆盖P/U/QA、五schedule、共享初始化与启发式；pilot仅在显式validation模式使用，future main/ablation/control的slot结构先用标记清楚的fixture测试；实际正式checkpoint到位后再验一次 | 预测/保留位置一致；先drop/后append、位置/因果性、不可恢复删除、prefix freeze、无query策略调用正确；score和缺失检查闭环；resume不重复/不混来源 |
| A5 · T2＋T1；依赖A4 | 在最终提交上运行T1证据与T2 freeze核验；检查runner修改是否进入source closure；确认训练freeze可用于拟执行环境 | 机器可读的开训检查记录，列出commit、source/data/model/gate/freeze hashes、15个配置、通过项与责任人 |
| A6 · T3，与A5协调 | 引用T2继续决定；明确Task U选(a)、U独立sink_recent比较；锁定P/U/QA的case数、方法、slot和analysis spec；准备最终数据隔离及job定义 | 最终评估计划与代码hash有记录；P的已绑定decisions不被意外修改；不查看final预测来调整范围 |

**A5通过后T1才开始正式训练。** A6可以在训练期间完成物化/清单准备，但所有分析选择须在final执行前固定。
若训练绑定源码变化，旧freeze必须拒绝；T1/T2按实际依赖重新完成受影响的gate、pilot/诊断与freeze。
评估新入口及其全部依赖也必须写入最终执行来源记录，不能通过遗漏新文件hash来避免审计。

验收对象还有两个容易遗漏的点：

1. Task P矩阵允许Task U训练的control策略在P上评估，这是已声明角色；Task U本轮仅使用U control。训练任务与评估任务应分别记录，不能覆盖或错误拒绝已声明交叉任务单元。
2. SQuAD已有full-cache验证不等于v3策略泛化验收。必须加载真实v3 pilot完成QA接口smoke，之后最终评估使用正式main checkpoint。

## D2：训练、逐批验收和评估准备（12/7）

| 负责人 | 与其他人并行做什么 | 前置与交付 |
|---|---|---|
| T1 | 执行固定队列：P三设置×三seed=9；P shock去投影特征×三seed=3；U fixed×三seed=3。每run48×8×4=1536轨迹。单GPU逐作业运行，独立目录与备份 | 依赖A5；每个完成run交出全journal、initial/best/final与日志；失败只用同配置恢复/重试，不换seed或截短当完整结果 |
| T2 | 每个run完成即审计，不等15个全完才检查；关注LOO/代理reward、有效梯度、冻结LLM、非恒定reward组、policy/entropy loss、验证选择和恢复完整性 | T1交出一个就审一个；按main/ablation/control分别生成审计索引；main还未完整时只报进度，不把partial index交给final |
| T3 | 完成P/U/QA最终输入/标签隔离、逻辑job矩阵与评分；准备failure示例模板、表图和统计脚本；对A1做错误注入与恢复检查 | 只用validation调试；未绑定真实正式checkpoint时preflight明确pending，不把fixture记成实验结果 |
| T1＋T3 | 实测不同任务/方法的每episode速度与加载/验证开销，估算全队列，安排GPU与备份 | D1开始测、D2持续更新；耗时与成本画像使用已训练策略前，先标记为估算 |

建议固定并记录训练顺序，交错三个训练设置，保留相同训练预算；顺序一经排定，不按看到的效果给某个设置额外训练。
3个共享初始化取相同seed的真实初始状态，核对不同main设置的初始权重一致；不把同一初始化复制成9个独立训练seed。

**逐任务解锁评估：**

- P主实验部分等待main完整9/9且T2索引pass；消融/控制对比等待对应3/3。可以按冻结子清单分批执行已验收stage，最后必须汇合为完整声明矩阵。
- U部分等待control完整3/3且T2索引pass。
- QA main部分等待main完整9/9；full-cache/closed-book与启发式可以在评估计划冻结后先执行。
- 正式GPU预测由T1统一执行更易保持环境一致；T3负责清单、评分和审计，T2负责策略身份与训练诊断。
- 分批执行不授权提前检查final效应来调整后续训练/方法；集中统计只在冻结清单完整审计后生成。

## D3：完成final、统计、系统成本与报告（12/8）

| 顺序 | 负责人 | 工作及交付 |
|---|---|---|
| B1 · 依赖已验收checkpoint | T2→T3 | 三类完整索引与3个初始化绑定实际SHA；把T2决定、analysis spec、模型/数据hash、runner源码和全job清单一起冻结。只填入真实checkpoint身份，不重选统计假设 |
| B2 · 依赖B1 | T1执行，T3监控 | 物化并校验final输入；在已提交的冻结版本执行全部job；失败保留日志并重试，完成输出不可覆盖；每个shard独立目录与身份 |
| B3 · 依赖B2对应清单完整 | T3＋T2 | 原始预测与标签join；检查unlabeled=0、missing=0、duplicate=0、wrong_checkpoint=0、unscored=0；逐case/slot/schedule核对三seed，不只检查整张表出现了三个seed |
| B4a · 依赖B3，三组分析可并行 | T3 | P/U/QA准确率与case数、case配对bootstrap、Holm三项机制family、U±5pp等效、分层/失败案例。先case内平均三seed，再整case重采样；QA按文章聚类 |
| B4b · 可随训练完成提前准备 | T2 | 三设置训练曲线、每seed结果/变化、初始化对照、投影特征消融和代理reward局限；完成T2.4/T2.5所需分析。去投影特征不是完全无内容控制 |
| B4c · 真实策略到位后可并行 | T1 | 在matched输入/schedule上测已训练策略的resident KV、峰值GPU/临时append workspace、controller、compaction与总耗时；标明warmup、同步与重复。旧未训练画像不能充作新结果 |
| B5 · 依赖B4a/b/c | 三方共同 | 从保存输出重建主表/早晚冲击图/QA表/消融表/成本表；复查数字与claim；冻结报告、代码、checkpoint索引与复现命令 |

研究完成不要求所有差异显著或U等效成立；结果可为负或不确定。必须按冻结规则报告缺口，不能把未完成单元算成成功结果。

## 规模与三天时间检查

当前P/U决定对应的理论job数（不生成final数据，仅由声明矩阵算数）：

| 部分 | 计算 | 预测episode数 |
|---|---|---:|
| P：96题、5启发式/特权方法、15个learned、3初始化、full-cache | 96×[1+5×(5+15+3)] | 11,136 |
| U：96题、4启发式、3个control、full-cache | 96×[1+5×(4+3)] | 3,456 |
| QA：沿用已冻96题，9 main+3启发式，full-cache和closed-book | 96×[5×(9+3)+2] | 5,952 |
| 合计（QA范围按上行落实时） | 11,136+3,456+5,952 | **20,544** |

QA行是沿用M2范围接入新main的执行安排；T3须在最终清单确认，不默默增加QA消融/位置先验等新实验。
15个训练job另外有23,040条prefix-only训练轨迹，validation/diagnosis/profile/warmup/重试额外计费时。
样本独立单位不是这些episode数：P/U各96个case、三个训练seed；QA按24篇文章聚类。

T1在D1提交实测ETA：训练剩余量、逐任务/方法评估耗时、加载/验证/IO及至少25%的恢复余量。
并行GPU分片只在来源/精度/硬件约定一致且分别记录后使用；成本测量避免竞争同一GPU。
若ETA超过可用窗口，三方应在final查看前明确延期或签发新的范围版本；已冻结的15作业不能悄悄改成少几个，核心9运行不能用pilot替代。

## 每个人现在的第一件事

- **T3：**交付兼容新P/U/QA清单和全部slot/基线的v3 runner/adapter及validation验收命令。
- **T1：**核对原BF16 GPU环境可加载真实pilot，准备队列/备份/速度实测，等待共同开训检查通过。
- **T2：**交付三类正式索引和shock初始化角色契约，配合runner验收、复验freeze，随后逐run审计。

本计划安排任务与交付，没有替任何负责人启动训练、冻结新final数据或执行final。
