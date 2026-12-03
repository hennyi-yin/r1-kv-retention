# T2 v3 实现与 CPU 验收报告 · 2026-12-02

**本次请求的内容特征、新策略、向量化删除、组内基线/代理奖励训练器、CPU 测试与判定标准均已实现并运行验证。**
使用作者的 canonical prefix-v2；真实 GPU v3 pilot 和主实验尚未执行，完成数仍为 0/2 和 0/9。

- [实验协议与判定标准](T2_V3_ACCEPTANCE.md)
- [CPU/GPU 运行与 T1/T3 交接](T2_V3_RUNBOOK.md)
- [实际证据](../evidence/t2v3_cpu_20261202/)
- [18 个候选配置](../configs/t2/v3_bf16/)

## 来源与分支核查

本次开始时远程只有 `main@3f51d7c` 与 `T3-taskP@98e762a`，均已读取。
PDF 的“五个未合并分支、T3 只有文档”是较早状态：main 已合入作者 T2、review、native T1 和 T3。
`02b0f0d` 是本次 main 的祖先，已用 Git 祖先关系确认。
本次没有采用被撤回的另一套 T2 算法或它的九次主实验。
完整提交号、PDF SHA256 和导入范围记录在 [branch_audit.json](../evidence/t2v3_cpu_20261202/branch_audit.json)。

Task P 沿用 T3-taskP 的生成布局/文本/随机性。本次发现输入 join 的兼容问题：
作者 v2 hash 为裸 SHA256，T3 加 `sha256:` 前缀。v3 的 Task P、Task U 包装与 episode 记录均统一为 T3 表示，
同时统一 random 的逐题 seed 和两个 pinned stop token，
并验证 T1/T3 输入检查与结果 hash 相同；旧 v2 的 hash 与历史证据不重写。

## 实现内容

| 内容 | 文件 | 本次验证 |
|---|---|---|
| 原始位置 block segment pooling | `scripts/t2/block_ops.py` | 空洞/部分块对独立逐块参考 |
| layer-14 V mean/max + 固定 16 维投影、候选归一化 | `scripts/t2v3/features.py` | 特征数值、固定 buffer、无 LLM 梯度 |
| 25→64→1、可学习正温度 | `scripts/t2v3/policy.py` | 1,730 参数、温度边界、内容消融 |
| 条件逐步选择、统一物理 gather | `scripts/t2/eviction.py` | v2 greedy 与 v3 sampling/log-prob 参考一致；cheap 方法无 K/V 特征 |
| 前缀停止、G=4 LOO 基线、代理奖励 | `scripts/t2v3/training.py`、`runtime.py` | 期望梯度枚举、正对照、query spy、真实日志 |
| 全部 askable code spans | `scripts/t2v3/task_adapter.py`、`tasks.py` | P 全部 8 span，U 全部 32 span，tokenizer replay |
| 原子恢复与来源核对 | `scripts/t2v3/training.py` | 恢复/完整运行权重逐位相同；篡改与跨配置拒绝 |
| T1/T3 加载及严格评分 | `scripts/t1/`、`scripts/t3/` 的小范围适配 | 新格式、精度、prefix/prediction/hash 对齐 |
| 配对诊断、开发判定、训练冻结、main 审计 | `scripts/t2v3/{evaluation,acceptance,freeze,handoff}.py` | CPU 不审批 GPU，baseline 去重，缺失 main index 拒绝 |

v2 默认生成路径保留，仅增加 `generate=False` 的前缀停止开关。
T3 共享新删除实现；无需 K-score 的启发式诊断字段为 null，分析器跳过这些未测量值。
T3 source manifest 绑定新 v3 依赖。旧 v2 自包含 notebook 已重建并经嵌入源码完整性测试；
它仍然执行 v2，不会悄悄启动 v3。

## 实际 CPU 测试

最终整套命令的 JUnit 和摘要在证据目录：**120 passed，1 skipped，2 deselected，9.04 秒**。
skip 是本地没有原始 SQuAD 文件；deselect 是两个继承的、会构造旧 synthetic final 题的测试。
新 final guard 使用 validation fixture 检查，不构造 final 题。

测试包含旧 T2、T1、T3、notebook 源码回归与新 v3 检查。
正对照使用可观察内容特征的两动作 bandit，组内训练后目标动作概率超过 0.95；这是梯度实现测试，不是 Qwen 结果。
CPU 张量后端用可见 token ID 构造确定性 K/V，不读取 reward label。

另实际执行 pinned tokenizer + CPU fixture 的四次更新，不依赖单元测试替身来报告运行状态：

| 项目 | 实测 |
|---|---:|
| 训练 context / case group / rollout | 8 / 8 / 32 |
| 策略参数变化 L2 | 0.3675212544 |
| 梯度有限、模型冻结、checkpoint logits 一致、投影不变 | 均通过 |
| 训练 query policy calls / query evictions / generated tokens | 0 / 0 / 0 |
| 组内 reward 有变化的比例 | 1.0 |
| nominal token-weighted capacity | 448 |
| realized token-weighted occupancy | 364 |
| 归一化动作熵，update 1→4 | 0.995006→0.955108 |
| 代理 reward，updates 1–4 | 0.4375、0.59375、0.5、0.5 |
| initial/best validation EM | 0 / 0；模拟器输出，无研究意义 |
| real model / real experiment count | false / 0 |

还实际恢复该完整 CPU run；完整性结果一致。
另跑 22 个模拟验证 episode 检查诊断路径：2 case ×2 schedule×(3 baseline+initial+learned)+2 full-cache。
机器判定保持 `pending`，未错误生成真实训练许可。
这些数值只说明数据、动作、梯度、日志、恢复和评估入口接通；不能拿 reward/熵变化声称实际任务学会内容。

CPU 二进制 checkpoint 留在本机 `results/t2v3_cpu_20261202/`，没有把模拟 checkpoint 放进正式九模型目录。
发布证据仅含配置、来源、紧凑日志、审计与测试记录；不含模型权重、原始 PDF 或多个 ZIP。

## 判定与下一步的准确边界

工程验收通过后，真实实验按以下顺序接续：

1. T1 在实际统一精度下跑新 gate（包括 T2/T3 Task P 生成答案对齐），再跑 fixed/shock 两个 12-update pilot。
2. 用真实生成 validation EM 对照 initial/启发式，并校准 proxy；满足预声明开发阈值才冻结 15 个正式训练作业。
3. 完成 9 main、3 content ablation、3 Task U control；九模型 main index 通过才可进入 T3 final matrix。
4. T3 完成新 Task P/U manifests、oracle/位置基线与正式统计；T1 重测新删除路径的 GPU 成本。

BF16 目标没有被 CPU 或旧 FP16 结果“验证”。当前旧 T1 数字是 v2 历史测量，新代码需要 fresh gate/profile。
T2.4 的代码/候选已交付，真实训练仍 0/9；内容消融仍 0/3，原 capacity-history 消融也未新跑。
SQuAD final、统计显著性与完整项目 M3 均未在此勾选完成。

判定文档区分工程通过、开发 go/no-go 与 final 研究主张；包含 strongest-baseline 配对比较、
同初始化对照、重新训练的消融、seed 与 case 不确定性分开、Task U 等效 margin 和失败止损规则。
