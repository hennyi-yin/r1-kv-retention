# 集成后代码审查 · 2026-12-06

审查对象：main `184f672787c3b868eea507ad07592b0ee24cf69b`，tree `38daf4c329736ded9cd9dc58b6d421755e8028be`。
结论：三个依赖PR已合并，真实pilot与训练freeze仍有效；**正式实验的首要阻塞是v3 final执行链尚未闭环**。
三天行动安排见[团队计划](TEAM_3DAY_PLAN_20261206.md)。本次不改学习方法、不执行CUDA训练或final。

## 合并与验证

| PR | 操作 | main合并提交 |
|---|---|---|
| [#10 T2](https://github.com/hennyi-yin/r1-kv-retention/pull/10) | 按已审查head合并 | `4bbcfc8e811904a2400cdb1ed76bef7eb8764557` |
| [#9 T1](https://github.com/hennyi-yin/r1-kv-retention/pull/9) | 将base从依赖分支调整为main，解除draft后合并 | `4eeb4a4015b8d8a9c5f454e546f0c209a31b2c14` |
| [#12 T3](https://github.com/hennyi-yin/r1-kv-retention/pull/12) | 按已审查head合并 | `184f672787c3b868eea507ad07592b0ee24cf69b` |

在独立worktree先预合并、验证，再通过GitHub API逐项合并；每一步的Git tree都与预验结果相同。
未强推、删除分支、绕过保护或启动实验。GitHub当时没有配置check-runs/status作业，验证依据为本次实际运行的本地检查。

- 集成回归：**182 passed / 1 skipped / 2 deselected，30.39秒**。缺原始SQuAD文件的生成测试skip；会生成final题的两个继承测试按约定deselect。
- T1离线证据核验：98个inventory文件、42个测量episode、14个独立reference匹配、17个训练候选，pass；其中2个pilot与15个正式候选不是17个正式训练结果。
- 在完整集成目录重新执行T2训练freeze独立核验：24个外层hash、57个原始文件、2组canonical run审计、360条预测重算、15个配置验证全部pass。严格投影逐位检查保持。
- 两个shell入口通过`bash -n`。这是语法检查，不代表旧M2 shell可以执行v3 final。
- [机器核验与原始测试记录](../evidence/team_integration_20261206/verification.json)。

## 全仓代码覆盖与版本边界

读取并盘点全部657个受版本控制文件中的142个代码文件：73个当前Python脚本（9,689行）、20个测试文件、45个归档证据脚本、2个shell入口、2个notebook。
Python文件逐一AST解析，无语法错误；[逐文件清单](../evidence/team_integration_20261206/code_inventory.json)保留路径、行数、SHA与顶层函数/类。
详细复核当前v3的训练、存储、数据、runtime、slot解析、评分和统计调用链；归档v1/v2代码按历史用途分类，不将其测试或结果累计为v3正式证据。
这不是对所有历史分支逐一执行GPU实验，也不等于整个final链已经实跑验收。

| 代码区域 | 当前职责/状态 | 后续负责人 |
|---|---|---|
| `scripts/t1/`、`t1_native*.py`、`t1_v31_*.py` | 物理KV、数值gate、原子队列、工程画像与证据核验；已具备旧/当前工程入口 | T1：原环境执行、正式调度与已训练策略成本 |
| `scripts/t2/`、`t2v2/` | 作者原型、共享删除与兼容层；仍被v3依赖 | T2：保持来源/删除语义，避免拿旧notebook开v3训练 |
| `scripts/t2v3/`、`t2v3_run.py` | 25维特征、1730参数策略、LOO训练、journal恢复、Task P/U适配、诊断/索引 | T2：15个正式run验收与学习分析 |
| `scripts/t2_v31_freeze.py`、`configs/t2/` | 决定、不可变证据重放、15作业训练freeze | T2/T1：集成/执行环境复验，不重写已签发记录 |
| `scripts/t3_taskp.py`、`t3_tasku.py` | 数据发布、校准、最终集隔离、freeze/materialize/matrix | T3：将决定与最终执行清单绑定 |
| `scripts/t3/matrix_run.py`、`t3_run.py` | 旧M2 final launcher、评分和完整性入口 | T3/T1：v3格式与全slot执行链补齐 |
| `scripts/t3_v3_analysis.py`、`artifacts/t3_v3/` | BF16审计、case配对bootstrap、Holm、Task U等效与SQuAD复核 | T3：在矩阵完整后使用；保持已锁定分析口径 |
| `scripts/t3_interop*.py`、旧M2 shell | 历史接口回放与旧运行流程 | T1/T3：只作兼容参考，不能替代v3验收 |
| `scripts/build_t2v2_colab.py`、notebook及旧T2分析 | v2交付/历史结果复现 | T2：保留版本边界，不用其checkpoint填正式v3槽位 |

## 必须关闭的具体缺口

| 优先级 | 发现与代码位置 | 影响及必须交付 |
|---|---|---|
| P0 | [matrix_run.py](../scripts/t3/matrix_run.py#L29)仅解析main，slot为旧`<T2 checkpoint index entry k/9>`；[Task P exporter](../scripts/t3_taskp.py#L327)产生按stage分组的新slot | CPU探针显示两种RL slot集合交集为0。T3需类型化解析main/ablation/control/initial，T2提供索引契约，final拒绝pilot替代 |
| P0 | [matrix_run.py](../scripts/t3/matrix_run.py#L80)把`inputs`视作prompt→path字典，且freeze/manifest根固定在旧`t3_m2`；[Task U exporter](../scripts/t3_tasku.py#L275)与Task P输出单一路径字符串及独立freeze | 不能把新矩阵直接喂给旧runner；需要统一/兼容元数据、任务freeze选择、输入/标签hash验证和完整性检查 |
| P0 | [matrix_run.py](../scripts/t3/matrix_run.py#L200)未向runtime提供`block_scores`；[runtime](../scripts/t3/runtime.py#L54)明确要求position_prior/oracle分数 | train-only prior和privileged oracle已有算法，但正式runner未接上。oracle标签访问必须限制在该参考方法，不可进入RL actor |
| P0 | 同一runner仅对`method_id == rl`加载policy；runtime不接受`untrained`方法名 | 需要把初始化作为执行时RL策略、统计时untrained角色处理，保留真实checkpoint身份；否则学习对照无法完成 |
| P0 | 自然QA已有BF16 full-cache/closed-book验证，旧M2 runner能加载main；但还没有新v3统一完整执行矩阵的验收 | 必须实际验证QA输入、v3 checkpoint、scorer、query语义和resume；不能把full-cache可答性当作训练策略泛化结果 |
| P1 | [v3分析器](../scripts/t3_v3_analysis.py#L58)只核对当前行的状态/唯一性/精度；`Table.values`对实际出现的seed求平均，contrast只比较整体seed集合 | 分析入口自身不保证每case每schedule都有3seed。CPU单行单seed探针可过audit；必须先对冻结job矩阵做严格覆盖审计，缺失/重复/错误seed须阻断统计 |
| P1 | [score入口](../scripts/t3_run.py#L168)遇到缺标签会计数并继续；旧check同样调用旧slot解析 | 新整合命令须将unlabeled、未评分、缺失job、错误checkpoint均设为失败，不能得到部分表后默默通过 |
| P1 | Task U `pending_team_decision`仍是历史说明；owner决定已经选择(a) | T3在自己的final freeze记录中引用12/6的T2决定并清除歧义，不变更已冻结的样本/基线/等效范围 |
| P1 | 训练source identity覆盖[t3模块及部分入口](../scripts/t2v3/contract.py#L83)，[T1 gate](../scripts/t1_native.py#L35)同样绑定这些字节 | 修改运行器可能使现有gate/freeze失效；先做依赖影响分析，再复验或重新走受影响gate/pilot/诊断/freeze，不能修改记录里的旧hash |

[接口CPU探针](../evidence/team_integration_20261206/interface_probes.json)只使用命名为review-validation-fixture的假输入，未生成或打开final。
这些缺口属于已知集成待办；合并通过并不意味着当前旧runner已经支持所有新矩阵。

## 已冻结、不得因final结果重选的口径

- 继续v3.1；原网络、LOO、等权代理reward、超参数、三seed和15个训练配置保持。
- Task P主对比shock vs random，early/late的case内平均EM；random选择依据为validation，不是final。
- Task U方案(a)：仅3个U fixed对照策略与启发式，独立比较sink_recent，±5pp等效界限。
- 5种轨迹：fixed_256、fixed_448、fixed_512、early_drop、late_drop。full-cache/closed-book为单列参考，oracle特权单列。
- 训练freeze已经签发；v3最终评估清单、runner验收和全部正式结果仍待完成。所有门槛见[12/6决定](T2_V31_FREEZE_20261206.md)。
