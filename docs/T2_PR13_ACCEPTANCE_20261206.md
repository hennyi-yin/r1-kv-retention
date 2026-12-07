# T2对T3 v3运行器的接口验收 · 2026-12-06

审查[PR #13](https://github.com/hennyi-yin/r1-kv-retention/pull/13)，head `9e73fb461f63787477ac9b20dff4c0d651e7f307`。
**T2索引接口确认通过；整体A4尚未放行。** 一处执行入口的冻结绑定检查需补齐，T1目标GPU上的smoke仍待完成。
本次没有更改T3实现、合并PR、启动训练或生成final数据。

## T2可直接确认的交接格式

- main、ablation、control分别使用`python scripts/t2v3_run.py audit --stage <stage> ...`生成的
  `t2v3.handoff.audit`输出，完整覆盖9/3/3、`pass=true`且各checkpoint状态complete。
- `main:{fixed,episode_random,shock}:s{7917,15511,29009}:best`：9个Task P主策略。
- `ablation:shock:s*:best`：3个投影特征消融；`control:fixed:s*:best`：3个Task U对照。
- 共享初始化取每个seed **main shock run的`initial.pt`**，不取pilot/final/best；共3个slot，分析标签为`untrained:main:shock`。
- 已读到的`read_index`/`resolve_slots`使用stage、training_setting和policy_seed匹配，核对SHA、selected update、backend与config，符合T2实际输出字段。
- main索引应同时包含initial/final身份；运行器会检查同seed不同主训练设置的初始化权重相同。正式checkpoint尚未生成，这项正式一致性不能用两个pilot替代验收。

## 已独立执行的核验

| 检查 | 实测结果/边界 |
|---|---|
| 全suite | 199 passed、1 skipped、2 deselected，32.29秒；skip缺原始SQuAD，两个final生成测试按约定排除 |
| T1证据 | pass：98个inventory文件、42条画像、14条独立reference匹配 |
| 训练来源 | 57个source hash全部一致；新`t3_v3_run.py`不在训练绑定集合中 |
| canonical训练freeze独立复验 | Windows CPU兼容环境中pass：24外层hash、57原始文件、2组审计、360预测重算、15配置验证 |
| validation plan | 每任务2题，428个job，matrix hash与T3提交的smoke摘要相同 |
| 无索引preflight | 正确报告18个pending，不冒充正式checkpoint就绪 |
| 真实pilot替代preflight | Windows CPU兼容环境、真实PT文件：18个slot全部解析，ready、无pending；全部标记pilot_substitute |
| 目标GPU smoke | 本机无CUDA，未执行；T3提交的428条smoke目前只有摘要，本次没有独立重算其全部原始预测 |

机器证据见[verification.json](../evidence/pr13_t2_acceptance_20261206/verification.json)。CPU/Wine核验没有执行Qwen前向。

## [P1] `run`缺少决定与分析配置的计划绑定检查

位置：[preflight](../scripts/t3_v3_run.py#L509)会验证`T2_DECISION`的文件SHA和`SPEC`的canonical hash；
但[cmd_run](../scripts/t3_v3_run.py#L534)在final路径只验证`--allow-final`、dirty状态和Python源码集合，
没有重复验证决定/分析配置的绑定。`load_plan`也只校验schema、job hash、seed与slot方法。

因此，在计划写出之后，将分析JSON作为一次已提交改动（Python源码不变），直接运行`run`就可绕过preflight的过期拒绝。
推理可能仍使用旧job计划，后续默认分析却读取新SPEC，使预声明分析与执行记录失去一致性。

已做离线故障注入：

1. 改变临时副本中的primary baseline，`preflight`按预期报“The T2 decision or analysis spec changed since the plan”。
2. 使用**工程假plan**、受控输入/slot stub与模型加载哨兵，`cmd_run`在同一过期SPEC下仍到达模型加载哨兵。
   没有生成真实final token、没有读取final标签、没有加载模型或GPU。

复现：[binding_probe.py](../evidence/pr13_t2_acceptance_20261206/binding_probe.py)与[结果](../evidence/pr13_t2_acceptance_20261206/binding_probe.json)。
从仓库根目录运行，先重建报告中的validation plan并设置离线环境；该脚本仅用于本次PR版本故障复现。

```bash
python scripts/t3_v3_run.py plan --split validation --cases 2 --output results/pr13_acceptance_20261206/plan.json
python evidence/pr13_t2_acceptance_20261206/binding_probe.py
```

探针调用实际`load_plan`，仅对工程假输入和模型/分词器加载作stub；修正共享加载校验后应在加载哨兵前拒绝。

建议T3将决定文件SHA、analysis spec的文件SHA/canonical hash校验提取为共享入口，在`load_plan`或各执行入口调用，
使`preflight/run/score/check`统一拒绝过期绑定；增加“SPEC改变/决定改变时，在加载模型前拒绝”的回归测试。
该修正只需改新runner和测试，不触及57个训练绑定文件；修正后新建validation plan并让T1使用新head验收。

## A4余下顺序

1. T3修正上述绑定保护并补回归；T2复核新head。
2. T1在实际执行机器、新目录、匹配模型/环境上依次执行`plan --split validation --cases 2`、
   `preflight --pilot-index ... --checkpoint-root ...`、`run`、`score`、`check`。
3. 保留plan/jobs、run_config、原始results、scored与check报告；428个job完整、无重复/缺失、仅oracle可读取特权标签、
   无prefix后策略调用、pilot_substitute标记正确。若测试resume，记录恢复前后身份与完成数。
4. 两项验收通过后再合并#13并放行正式训练；真实main/ablation/control到位后，final预检必须再使用真实9/3/3索引，禁用pilot替代。

按已经固定的方案冻结P/U数据与隔离标签可以独立准备；最终执行清单和final预测仍应等待新runner修正、A4与合并。
20,544×0.73秒≈4.17GPU小时只是T3机器上的粗估，还需加加载、审计、评分、重试及T1机器实测差异。
