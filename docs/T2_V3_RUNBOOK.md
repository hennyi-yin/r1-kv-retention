# T2 v3：运行与交接

本版本使用作者 prefix-v2 基础代码，方法和判定见 [协议](T2_V3_ACCEPTANCE.md)，
本机实际结果见 [执行报告](T2_V3_IMPLEMENTATION_20261202.md)。不需要额外源 ZIP。
旧 `T2_T3_PrefixV2.ipynb` 仍是 v2 笔记本，已同步共享删除代码，但不会运行 v3。

## 本机 CPU

使用已安装 PyTorch/Transformers/pytest 的 Python。tokenizer 必须是本地 pinned Qwen3 snapshot；
CPU fixture 不加载 Qwen 权重，也不申请 GPU。

```bash
export R1_TOKENIZER_DIR=/path/to/Qwen3-1.7B-70d244c
export HF_HUB_OFFLINE=1
python scripts/t2v3_run.py cpu-smoke --tokenizer-dir "$R1_TOKENIZER_DIR" --output results/v3_cpu
```

输出明确标记 `CPU_TENSOR_FIXTURE_NOT_LLM`，其验证 EM 没有研究含义。
恢复同一目录加 `--resume`。原子状态在 updates/；临时 `.tmp` 不是已完成 update。

```bash
python -m pytest tests -q \
  --deselect=tests/test_t3_data.py::test_synthetic_prompt_replay_and_span \
  --deselect=tests/test_t3_data.py::test_splits_disjoint
```

排除的两个继承测试会构造旧 Task U 的实际 final case；本次保持 final 关闭。
新 Task P 测试通过把 validation fixture 的 split 改成 final 检查 guard，不生成最终题。
本机 T3 tokenizer 测试另需其模型 cache（如 `HF_HOME` 已有 pinned snapshot）；离线测试不下载模型。
SQuAD 原始文件缺失时，相应数据生成测试会 skip，不把 skip 记成通过。

## T1 的真实 GPU pilot

Python/PyTorch/CUDA 版本沿用 T1 可运行环境并记录；Transformers 固定 `4.57.6`。
模型 revision 固定 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。
`R1_MODEL_DIR` 允许使用 T1 本地模型目录，权重 SHA256 与 `configs/t1_native_v2/model_assets.json` 核对。

```bash
export R1_MODEL_DIR=/path/to/verified/Qwen3-1.7B
python scripts/t2v3_run.py gate --model-dir "$R1_MODEL_DIR" --precision bf16 --output results/v3_gate_bf16
```

gate 必须在当前源码和实际 BF16 下通过。BF16 失败不能复用 FP32/旧 FP16 gate；
若团队决定全矩阵改为 FP16，使用新输出、`--precision fp16`，并重新 prepare/freeze，所有比较统一精度。
本次不自动购买资源，不在 Mac 上假装运行 CUDA。

BF16 候选已在 `configs/t2/v3_bf16/`。需要新精度目录时：

```bash
python scripts/t2v3_run.py prepare --precision fp16 --output results/v3_configs_fp16
```

固定与 shock 各一个 pilot；每条命令单独一个 run 目录：

```bash
python scripts/t2v3_run.py train --config configs/t2/v3_bf16/v3-pilot-fixed-s7917.json --gate results/v3_gate_bf16/gate.json --output results/v3_runs/v3-pilot-fixed-s7917
python scripts/t2v3_run.py train --config configs/t2/v3_bf16/v3-pilot-shock-s7917.json --gate results/v3_gate_bf16/gate.json --output results/v3_runs/v3-pilot-shock-s7917
python scripts/t2v3_run.py audit --configs configs/t2/v3_bf16 --runs results/v3_runs --stage pilot --output results/v3_pilot_index.json
python scripts/t2v3_run.py diagnose --precision bf16 --gate results/v3_gate_bf16/gate.json --checkpoints results/v3_runs/v3-pilot-fixed-s7917/best.pt results/v3_runs/v3-pilot-shock-s7917/best.pt --output results/v3_diagnosis
```

`diagnose/summary.json` 包含各 schedule 的真实 EM、相对 initial/基线增益、proxy/EM 校准与机器判定。
24 个验证 case，全 cache 24 次、三基线 144 次、两策略各自 initial/best 共 192 次，共 **360 个 episode**。
基线只记录一次，不复制成更多独立样本。诊断只允许 validation，不打开 final。

## 冻结与主矩阵

达到开发标准才创建 training freeze。未通过时命令拒绝生成 freeze，保留负结果并按截止点决定停止调参。

```bash
python scripts/t2v3_run.py freeze --configs configs/t2/v3_bf16 --runs results/v3_runs --diagnosis results/v3_diagnosis/summary.json --output results/v3_training_freeze.json
```

freeze 绑定 9 main +3 content ablation +3 Task U control 配置、源码、通过的真实 gate 与 pilot 证据。
T1 用现有队列逐条执行下面的形式；中断时原命令加 `--resume`。
`--max-updates N` 表示本次最多再提交 N 次更新，用于可控暂停，并非伪造完整 run。

```bash
python scripts/t2v3_run.py train --config configs/t2/v3_bf16/v3-main-fixed-s7917.json --gate results/v3_gate_bf16/gate.json --freeze results/v3_training_freeze.json --output results/v3_runs/v3-main-fixed-s7917
python scripts/t2v3_run.py audit --configs configs/t2/v3_bf16 --runs results/v3_runs --stage main --output results/v3_main_checkpoint_index.json
```

同样可以 audit `--stage ablation`、`--stage control`。缺失作业会写出完整缺失表并返回非零，不把候选当完成。
T3 `resolve_checkpoints` 支持 v3 main index，只接受九个经审计的真实 CUDA main best checkpoint；
pilot、CPU、不同精度、篡改投影或错误 schema 都不能替代。

## T3 数据与评估交接

- Task P 生成器来自 T3-taskP，本次 `context_hash`、random seed 和两个 pinned stop token 统一为 T3；Task U 输入来自作者原 v2。
- 新 Task P/作者 Task U 的 final 数据 manifest 仍需 T3 在 GPU pilot 后冻结；旧 syn-v1 freeze 不覆盖它们。
- 策略加载器支持 v3，T3 scorer 已把 `synthetic_priority` 路由到严格四位数字评分；SQuAD 不变。
- T2 val 默认沿用作者 32-token query chunking；T3/T1 默认 whole-query。两者 prefix 一致，
  CPU 检查与真实精度 gate 都比较答案；最终统一使用 T3 whole-query。若 GPU 不一致，先修正或重新冻结，不能忽略。
- oracle、真正的位置学习 baseline、Task P/Task U/SQuAD final jobs、成簇统计和真实成本复测由 T3/T1 接续。
- 旧 v1/v2 的 logs、scorer 字符串和实验来源保留；不要用新版 schema 给旧 checkpoint 换标签。

本次结果保存在普通文件夹，不触发连续 ZIP 下载；要归档时保留一个完整结果包即可。
