# 补充实验：T2 索引工具与 T3 交接

2026-12-10。T2 负责实现和维护索引工具；T1 在执行机器完成训练后生成正式索引；T3 消费索引并评估。本文不把旧运行或 CPU 测试计作新增训练。

## PR 审查范围

- **#20 `1512d9d3ff8b9ae9808403da09085a825224086b`：通过 T2 数据与协议审查。** 准确提交上的 18 项测试通过；用锁定 tokenizer 独立再生成的 96 条 development 输入、标签与提交内容完全相同，与其他已发布上下文无交集。六条轨迹均通过预算、真实驻留、删除生效、恢复段和未见性检查；57 个训练绑定源文件保持原哈希。未生成或打开新 final。
- **#22 `640d8aaacef25cd6288cf7c238d778f0e7e3abb2`：确认四个基线。** `sink_recent`、`k_norm`、`random`、`position_prior`；每个 case/trajectory 各一次，不随训练 seed 重复。`full_cache` 每题一次、无预算约束，单列参考。没有加入 oracle、Task U 或 SQuAD。总任务仍为 `192 × [6 × (32 + 4) + 1] = 41,664`。
- #22 的三项主要比较和 Holm 家族与 T2 spec 一致，统计测试对同一分数张量得到相同结果。与本次索引代码的集成 CPU 测试为 308 项通过。这不替代 T1 执行机的 CUDA 验收，也不是二十份新检查点已经交付。

机器证据位于 [evidence/t2_supp_index_20261210](../evidence/t2_supp_index_20261210)。#20 → #21 → #22 的合并次序不变；本次未代为合并。

## 索引与冻结边界

新增入口 [tools/t2_supp_index.py](../tools/t2_supp_index.py) 调用原 `t2v3.audit.verify_run(require_current=True)`，没有修改原训练器、原 handoff 或训练绑定源码，也没有修改 supplementary matrix、analysis spec、训练 wrapper 或数据设置。

| 索引 | 原有三种子 | 新增五种子 | T3 合计 |
|---|---:|---:|---:|
| `main` | 9 | 15 | 24 |
| `ablation` | 3 | 5 | 8 |

新索引沿用 `t2-t3-prefix-v3 / group-loo-prefix-v3.1` 格式，阶段仍叫 `main`、`ablation`。其中 `projection_masked` 对应 `ablation/shock`。不需要修改 #22 的解析器。

工具执行以下检查：

1. 当前矩阵、父冻结、三项分析配置、轨迹规则和各配置数据来源匹配；new 模式还必须通过 supplementary freeze/gate 的绑定检查。
2. 二十个声明运行全部存在，训练日志、原子 journal、48 次更新、1536 个 rollout、代理奖励、组内留一基线、梯度和完整性记录通过原审计器复算。
3. `best.pt` 必须来自原 ID validation 的最早训练后最高分；不能用 development/final 重新挑选，不接受 initial 或任意 final 冒充 best。
4. 真实 CUDA BF16，模型 revision、资产哈希、GPU、PyTorch、Transformers 和环境约定与原实验一致；new 运行记录的 gate 哈希必须对应所提供 gate。
5. 全部运行的环境、训练源、数据、case bank、projection 一致；同一种子四个组的 initial 权重逐张量完全相同。
6. 任意缺失、无效或不配对，**main 和 ablation 都为 `pass:false`**；命令返回非零。输出只允许新目录，避免覆盖已有交付。

## T1 执行顺序

在 #20/#21 合入且目标环境通过验收后，按 [T2 实验方案](T2_SUPP_DESIGN_20261210.md) 建立 supplementary freeze 并运行二十个新配置。继续使用原训练预算和 ID checkpoint 选择规则。所有运行目录必须在一个根目录下：`NEW_RUNS/<run_id>/`。

训练完成后，使用该批训练实际使用的 freeze 和 gate：

```bash
python tools/t2_supp_index.py \
  --runs NEW_RUNS \
  --freeze SUPPLEMENTARY_FREEZE.json \
  --gate SUPPLEMENTARY_GATE.json \
  --output NEW_INDEX_DELIVERY
```

交付 `main_index.json`（15 条）、`ablation_index.json`（5 条）、`audit.json`，以及二十个完整运行目录。三个文件都应随交付归档，两个索引均须 `pass:true`；检查点的绝对路径可以通过 T3 的 `--checkpoint-root` 重映射。

`--origin reused` 只用于复核原有十二个运行，输出 9/3 行；不得拿它充当新种子索引。Mac 与原 Windows 环境生成投影的细微数值差异会触发原严格检查，因此正式索引应在 T1 原执行环境生成；本次旧运行复核使用了兼容的 Windows CPU 离线环境，没有放宽检查。

## T3 接收与放行标准

#22 合入、T3 冻结 192 题并写好 final plan 后，同时提供四份索引：

```bash
python scripts/t3_supp_run.py preflight \
  --plan artifacts/t3_supp/final_plan.json \
  --index main=ORIGINAL/main_index.json \
  --index ablation=ORIGINAL/ablation_index.json \
  --index main=NEW_INDEX_DELIVERY/main_index.json \
  --index ablation=NEW_INDEX_DELIVERY/ablation_index.json \
  --checkpoint-root ALL_RUNS
```

放行须同时满足：32 个 slot 全部 resolved、pending 为空、八种子的四组初始化配对、模型资产/源码/数据绑定有效，并完成执行机 development smoke。随后才跑 final；覆盖和评分检查通过后才使用冻结的三项比较产生主张。T3 负责冻结 final 数据，T1 负责实际训练与执行机验收，T2 负责训练交付审计和主张边界。

## 本次实际验证与限制

- 索引故障路径测试 13 项；T2 全套 CPU 283 项通过；与 #22 集成全套 CPU 308 项通过。唯一 warning 为既有 ZIP 重名拒绝测试主动构造的重复条目。
- 原有十二个真实运行严格审计通过，输出 main 9/9、ablation 3/3，四组初始化逐张量一致。该证据只验证原运行复核与工具实现。
- 把实际生成的原运行索引交给 #22 的消费者，十二个 slot 全部解析成功；八种子 development 计划中的二十个新增 slot 如实显示 pending，三个旧种子的四组初始化配对通过。此检查没有执行 LLM 推理。
- 二十个新增训练尚未在此工作区交付，缺失测试得到 main 0/15、ablation 0/5、两个索引均不通过。直接把旧 shock 运行声明为新种子，会在读取策略前因配置不符而拒绝。
- 未启动新增 GPU 训练；未生成、查看或评估 supplementary final；不以 development 工程跑分或替身检查点主张 shock/内容特征收益。
