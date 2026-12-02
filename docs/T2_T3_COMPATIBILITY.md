# T2 与 T3 协议兼容 · prefix-v2

更新：2026-12-01。依据远程 `T3` 分支提交 `9a0e7217057c539b28e2a3965692fbbe8433c0cf` 的 [T3 M1 协议](T3_M1_PROTOCOL.md)。远程 `main` 仍为 `a44dc3d`，本次检查未发现 T1 实现分支。T3 分支目前仅新增协议文档，未包含自然任务生成器或正式 evaluator。

用户已要求先按 T3 协议完成 T2 兼容，再合并训练。下面将可执行接口统一到 T3；具体训练规模仍是候选配置，不能将接口完成写成九次主实验完成。

## 协议差异及采用的规则

| 项目 | 历史 T2 pilot：t2-v1 | 本次兼容版本：t2-t3-prefix-v2 |
|---|---|---|
| 合成奖励 | 提取第一个四位数字 | 去首尾空白后，必须恰好四个 ASCII 数字且等于 gold |
| 淘汰边界 | 文档、query、decode 都 enforce cap | 只在 prefix；最后一个 prefix chunk enforce 后冻结，query/decode 不再调用 policy 或淘汰 |
| query/decode 占用 | 继续受原 cap 约束 | 可以超过 prefix cap，单独记录 query 起点和全 episode 峰值 |
| Prompt | 手工拼接非思考结尾 | 固定 tokenizer revision，`enable_thinking=False`，assistant侧`Code:`提示；对完整渲染 prompt 分词后按边界切开，并验证 token 重放一致 |
| 训练平均容量 | 384 | 448；fixed=448，episode_random 有 1/4 episode 用256、3/4用512，shock 低谷占1/4文档 |
| 训练冲击 | 512→256→512，低谷占1/2 | 同容量，1024-token prefix 的 chunk 8–11 为低谷 |
| 早/晚测试候选 | 192/576、不同低谷长度规则 | T3 的256/512、低谷chunk 6–9或10–13，累计预算458752 |
| K-norm | 最小 RMS 先删 | `k_norm` 为最大 RMS 先删；原方向改名 `k_norm_min_diag`，仅用于validation诊断 |
| 数据 namespace | synthetic-v2，1/2/3百万seed | `syn-v1-<seed>`；train从51000、validation从52000、final从53000开始 |
| 控制器 | 353参数，9→32→1 | 结构保持不变；checkpoint schema、scorer、prompt和环境版本显式分开 |

**旧 checkpoint 的形状相同不代表实验协议兼容。** `t2v2.training.load_policy` 会拒绝 t2-v1；旧的真实 Colab 结果保留在 [原结果报告](T2_COLAB_M2_RESULTS_20261115.md)，不并入新表格。改动后的 runtime 必须重新过 gate。

新版终点采用T3的all-case strict EM及配对 **late-minus-early**；原T2的early-minus-late符号必须转换，不能直接拼图。训练设置间差值仍可报告，但旧方案的唯一主要OOD对比不能在未说明协议变更时沿用。T3提出的96题final只是候选，不能承诺足以检出5个百分点差异；最终规模须结合资源与case不一致率冻结。

## Prompt的开发集修订

先按不带Code提示的版本完成三设置短训和行为诊断，保留在`results/t2v2_20261201/`。其中训练格式失败率为37.5%–56.25%。在三道开发题上比较两种prompt：full-cache两者均3/3正确；recent的严格EM从0/3变为1/3、格式失败从3/3变为0/3，而提取式EM仍为1/3。这说明修订主要解决格式约束，不能宣称提高了检索能力。

按T3建议采用`qwen3-nonthinking-prefix-v2-code-cue`作为后续兼容候选，严格scorer不变，生成的`Code:`属于prompt而非被评分continuation。所有设置、baseline及full-cache统一采用同一prompt；自然QA保持自己的任务prompt。新候选配置在`configs/t2/t3_prefix_v2_codecue_fp16/`，独立gate/短训目录为`results/t2v2_codecue_20261201/`，不会覆盖或重命名旧结果。原始不带cue源码已保存到证据中的`plain_prompt_source_snapshot.json`。

这次只用validation进行prompt开发，不能把三题的改善当作最终泛化结论。正式样本量与完整训练配置仍未冻结。

## T2 提供的接口

- `scripts/t2v2/runtime.py::run` 接收 T3 的 tokenized `prefix_ids`、`query_ids` 与 `decode`，不接收 gold 或证据位置。实际 `Retainer` 只接收当前合法候选块的九列张量特征。
- `scripts/t2v2/tasks.py::validate_pair/score` 在 runner 外验证 input/label join，再严格计算合成 EM；自然 QA 支持 T3 约定的非空 alias normalization。实现 scorer 不代表自然数据集已经构造完成。
- prefix 全程按16个原始位置分块，保护含sink `<8` 或最新48位置的整个块；所有 constrained 方法共用同一淘汰实现。容量下降前与append后均 enforce，删除不可恢复。
- `scripts/t2v2_run.py evaluate-cases` 直接读 T3 input/label JSONL。当前入口只接受 validation，拒绝 final；正式 T3 evaluator 和 final manifest 冻结仍需完成。
- runtime输出prediction、stop reason、生成/写入token数、query起点与peak占用、prefix trace及物理KV bytes；训练/评估入口附加策略与任务信息。`scripts/t2_t3_export.py`将已保存rollout补齐为T3统一结果：run/checkpoint ID、training_setting、policy/baseline seed、case/config ID、实际执行基线Git commit、逐文件源码hash及model revision。导出不重新评分；自然QA使用独立scorer版本，并需从原标签元数据补充真实QA prompt版本（`--labels`），不能误标为合成Code提示。未提交源码不能只用Git commit复现。
- 动作日志新增 chosen block、删除位置、候选数、相对位置、K-RMS范围/标准差、归一化熵、与均匀分布的KL、top-2 logit margin。诊断模式另存候选特征，支持对照与离线解释；gold及未来query仍不进入观测。
- `position_only`是按位置淘汰最旧合法块的诊断启发式，与recent预期同轨迹；它不是额外训练的position-only网络，也不替代T2.5容量变化特征消融。
- runner 的 `synchronized_timing=True` 开启同步分项测时，诊断/外部评估入口已使用；普通训练只同步总耗时，分项标为host enqueue时间，不能冒充GPU执行时长。MPS没有CUDA peak分配时输出null，不能填0。

## 任务池、训练预算与恢复

提供256个独立训练context、24个候选validation case。按记录位置first/middle/last确定性分层，固定seed范围，实际证据token span保存在标签；不根据模型正确性筛题。prefix精确1024 token，所有事实完整保留，必要中性padding放在事实之前。不同split检查prefix hash不重复。

九个候选主配置保留8192 episode、batch32、256更新，因此是**256题池重复32个epoch**，不是8192个独立训练context。每epoch按固定data seed重新打乱，所有设置和policy seed共享同一任务顺序；容量RNG与动作RNG独立。该决定解决T3的256题池与旧T2训练episode数量之间的差异，但主规模仍待真实队列评估，未自动冻结。

三pilot候选各16 episode、batch8、2更新，validation为6题×2个ID schedule，在初始化与第2更新各评估一次。这只做新协议短训验收。若修改正式训练规模，三设置及三seed必须同步，不能只给shock更多更新。

每次更新将策略、Adam、动作RNG、EMA、验证选择结果及该batch完整日志原子写入 `updates/uXXXXXX.pt`。中断后仅恢复已提交的连续更新；未提交的batch重放，最终episode索引不重复。`--resume`要求config、源码、数据池、模型权重和环境完全匹配；不同设备/精度/协议不能拼成一个run。损坏checkpoint不按成功计数。

## 九检查点索引与训练顺序

`audit` 检查三设置×三个seed的覆盖、共同预算、best/final/initial checkpoint、更新数、逐episode索引与split、validation选择规则、冻结模型完整性、源码/环境/数据池一致性。缺失或mock诊断结果不计入 `complete_real_runs`。重复使用训练题池是预期行为，唯一性按episode索引检查，另报unique cases。

```bash
# 1. 配置；Colab/T4用fp16，支持原生BF16的统一运行队列可新建bf16矩阵。
python scripts/t2v2_run.py --precision fp16 prepare --output configs/t2/t3_prefix_v2_codecue_fp16

# 2. 新协议gate，不能复用旧t2-v1的gate。
python scripts/t2v2_run.py --device cuda --precision fp16 gate --output results/prefix_v2/gate

# 3. 三设置短训，已有同源更新可加--resume。
python scripts/t2v2_run.py --device cuda --precision fp16 queue --stage pilot --configs configs/t2/t3_prefix_v2_codecue_fp16 --runs results/prefix_v2/runs --gate results/prefix_v2/gate/gate.json

# 4. 检查点和训练日志审计。
python scripts/t2v2_run.py audit --stage pilot --configs configs/t2/t3_prefix_v2_codecue_fp16 --runs results/prefix_v2/runs --output results/prefix_v2/pilot_index.json

# 5. 对已训练policy补initial、position-only、recent、K-norm双方向等配对诊断。
python scripts/t2v2_run.py --device cuda diagnose --checkpoint results/prefix_v2/runs/v2-pilot-shock-s7917/best.pt --gate results/prefix_v2/gate/gate.json --cases 6 --output results/prefix_v2/diagnostics
```

Mac真实诊断可将 `--device cuda` 换成 `--device mps`，仍须重新gate。不得将MPS与CUDA的不同seed混成统一的主比较。

T3提供自己的validation cases后，无需修改环境或scorer：

```bash
python scripts/t2v2_run.py --device cuda evaluate-cases --checkpoint results/prefix_v2/runs/v2-pilot-shock-s7917/best.pt --gate results/prefix_v2/gate/gate.json --inputs inputs.validation.jsonl --labels labels.validation.jsonl --output results/prefix_v2/external_validation
```

生成T3的统一result JSONL（`--base-commit`记录该批实验实际执行时的基线commit，逐文件源码hash仍保留，不能使用示例占位符）：

```bash
python scripts/t2_t3_export.py --episodes results/prefix_v2/external_validation/episodes.jsonl --checkpoint results/prefix_v2/runs/v2-pilot-shock-s7917/best.pt --output results/prefix_v2/t3_results.jsonl --run-id prefix-v2-validation --base-commit <actual-40-character-base-commit>
```

主训练入口为 `queue --stage main`，显式要求与九个config及当前源码匹配的 `freeze.json`。这是实验版本与资源预算记录，不是新增购买或账号授权流程。冻结记录的字段：

```json
{
  "schema_version": "t2-t3-prefix-v2",
  "source": {"<source path>": "<sha256>"},
  "config_sha256": {"<each of nine run IDs>": "<config digest>"},
  "v2_pilot_pass": true,
  "runtime_budget_reviewed": true,
  "T1_T3_contract_reviewed": true
}
```

占位示例不能直接启动主训练。先将短训结果、实际资源测量、数据/prompt/scorer/边界检查与候选队列估算记录齐全，再生成真实freeze；自然任务生成、closed-book控制和正式final统计仍属T3/T1整合工作，不能靠把布尔值改成true代替。

## 完成定义

T2兼容实现完成需要：严格scorer与prompt重放通过，真实模型prefix gate通过，三设置新协议短训通过且日志可解释，T3输入可直接运行，checkpoint可在独立进程加载，断点恢复不重复，九配置与缺项索引可交接。

T2.4的“九次主训练结果验收”只能在合并训练后完成。当前兼容工作不提前勾选九次主训练，不修改T1/T3未完成事项，也不把可选消融挤在核心九运行之前。
