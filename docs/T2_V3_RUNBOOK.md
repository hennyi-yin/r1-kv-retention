# T2 v3.1 运行与交接

更新：2026-12-03。基于作者canonical T2并合入T3-taskP `bcdc9b5`。
当前方法与门槛见 [判定标准](T2_V3_ACCEPTANCE.md)，本轮结果见 [复审报告](T2_TRAINER_REVIEW_20261203.md)。
旧prefix-v2 notebook仍运行v2；本版使用以下CLI，不需要源ZIP或连续下载多个结果包。

12/6继续决定、Task P/Task U独立基线选择及已签发训练freeze的核验入口，见
[T2 v3.1决策与冻结记录](T2_V31_FREEZE_20261206.md)。此处保留原始执行命令；不要重复跑已完成的pilot，
也不要把训练freeze当作final运行器已验收或最终评估已获授权。

## CPU检查与可恢复实跑

使用已经安装PyTorch/Transformers/pytest的Python，以及本地pinned tokenizer，不加载Qwen权重。

```bash
export R1_TOKENIZER_DIR=/path/to/pinned/Qwen3-1.7B/snapshot
export HF_HUB_OFFLINE=1
python -m pytest tests -q \
  --deselect=tests/test_t3_data.py::test_synthetic_prompt_replay_and_span \
  --deselect=tests/test_t3_data.py::test_splits_disjoint
python scripts/t2v3_run.py cpu-smoke --tokenizer-dir "$R1_TOKENIZER_DIR" --output results/v31_cpu --max-updates 1
python scripts/t2v3_run.py cpu-smoke --tokenizer-dir "$R1_TOKENIZER_DIR" --output results/v31_cpu --resume
python scripts/t2v3_run.py verify-run --run results/v31_cpu
```

两个deselect的继承测试会构造旧final样本；其余测试不打开final。原始SQuAD文件未下载时对应生成测试skip。
T3旧tokenizer测试需可用的pinned模型cache/HF_HOME；离线测试不自动下载模型。
CPU结果明确标记mock_NOT_LLM；其EM不是Qwen质量，不能批准正式矩阵。

`journal.json`是更新提交依据。中断后用同配置/源码/数据/执行设置的`--resume`；
损坏文件会拒绝恢复，不能通过重跑覆盖痕迹。旧源码目录不能接续新版训练。
正常异常会释放training.lock；硬退出后若有stale lock，应确认原进程结束再移除该锁。
完整run的resume只核验返回，不重写已完成文件。

## T3数据与真实GPU gate

已合入的T3 bank位于 `artifacts/t3_taskp/data/`，Task P真实训练会核对并读取这些发布文件。
若要重建，先记录并对比新旧manifest，不覆盖已有实验目录或既有freeze：

```bash
python scripts/t3_taskp.py build
```

T3已提交24题BF16 full-cache=24/24的验证。它不代替当前完整源码/执行设置的T1数值gate。
同一研究必须统一精度、硬件约定和模型revision；本机CPU不代跑CUDA。

```bash
export R1_MODEL_DIR=/path/to/verified/Qwen3-1.7B
python scripts/t2v3_run.py gate --model-dir "$R1_MODEL_DIR" --precision bf16 --output results/v31_gate_bf16
```

本地模型由T1 assets核对权重SHA256；revision固定 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。
gate绑定TF32、确定性等执行设置；变更后必须新gate。BF16失败不能复用FP32或旧FP16的通过标签。
如统一改为FP16，需要新候选目录和整套验证：

```bash
python scripts/t2v3_run.py prepare --precision fp16 --output results/v31_configs_fp16
```

## 两个pilot、配对诊断与训练冻结

BF16候选保持 `configs/t2/v3_bf16/`。fixed/shock各一run：

```bash
python scripts/t2v3_run.py train --config configs/t2/v3_bf16/v3-pilot-fixed-s7917.json --gate results/v31_gate_bf16/gate.json --output results/v31_runs/v3-pilot-fixed-s7917
python scripts/t2v3_run.py train --config configs/t2/v3_bf16/v3-pilot-shock-s7917.json --gate results/v31_gate_bf16/gate.json --output results/v31_runs/v3-pilot-shock-s7917
python scripts/t2v3_run.py audit --configs configs/t2/v3_bf16 --runs results/v31_runs --stage pilot --output results/v31_pilot_index.json
python scripts/t2v3_run.py diagnose --precision bf16 --gate results/v31_gate_bf16/gate.json --checkpoints results/v31_runs/v3-pilot-fixed-s7917/best.pt results/v31_runs/v3-pilot-shock-s7917/best.pt --output results/v31_diagnosis
python scripts/t2v3_run.py freeze --configs configs/t2/v3_bf16 --runs results/v31_runs --diagnosis results/v31_diagnosis/summary.json --output results/v31_training_freeze.json
```

`diagnose`先核验run所有文件/journal并重放训练语义；再保存原始预测/保留位置、重算EM/proxy。
24个case：full-cache24次、三个共享baseline144次、两策略各自initial/best192次，共360条validation episode。
只用fixed_448/id_shock；基线不复制成额外独立样本。summary绑定episodes SHA和best/initial SHA。
freeze再独立重算配对摘要；条件不足或内容改动均拒绝放行。CPU评估永远pending。

## 评估设置口径（表格第6步）

第6步统一写为：**在相同测试题上评估全部5种容量轨迹，报告固定容量表现，并比较预算匹配的早降与晚降效果。**
“4档预算”的表格说明不符合当前协议；也不能把这5种轨迹称为5个不同的固定预算档位。
正式评估采用 **3个固定容量 + 2种动态轨迹**，以 [T3协议](T3_M1_PROTOCOL.md#baselines-and-capacity-controls)
和 [`TEST_SCHEDULES`](../scripts/t3/schedules.py) 为准：

| schedule ID | 前缀容量轨迹 | 名义平均容量 |
|---|---|---:|
| `fixed_256` | 始终256 | 256 |
| `fixed_448` | 始终448；动态轨迹的平均名义预算参照 | 448 |
| `fixed_512` | 始终512 | 512 |
| `early_drop` | 512→256→512；零基chunk 6–9为低谷 | 448 |
| `late_drop` | 512→256→512；零基chunk 10–13为低谷 | 448 |

前缀为1024 token、每chunk 64 token；早降/晚降均有4个低谷chunk。
两者与`fixed_448`的名义累计预算均为458752（输入token数×容量token数）。
名义预算相同不代表实际驻留量相同；须另报逐chunk occupancy、query前驻留量及峰值KV。

`id_shock`只用于训练/ID验证，不计入上述5种正式测试轨迹；checkpoint仍仅按
`fixed_448`/`id_shock`的validation选择，early/late不参与选checkpoint或改奖励。
`full_cache`（以及适用任务的`closed_book`）为单列参考，不计入受限轨迹数量，避免按5种轨迹重复计算参考样本。

## 正式矩阵与T1/T3

训练freeze绑定15作业；一条命令形式如下，其余由T1队列逐条执行，所有run目录唯一：

```bash
python scripts/t2v3_run.py train --config configs/t2/v3_bf16/v3-main-fixed-s7917.json --gate results/v31_gate_bf16/gate.json --freeze results/v31_training_freeze.json --output results/v31_runs/v3-main-fixed-s7917
python scripts/t2v3_run.py audit --configs configs/t2/v3_bf16 --runs results/v31_runs --stage main --output results/v31_main_checkpoint_index.json
```

恢复加`--resume`；`--max-updates N`只表示本次最多再提交N次更新，不是缩减完整研究预算。
audit可选`ablation`和`control`。索引含best、initial、final的路径/hash及选择更新；
main initial取每seed同初始化的代表，T3 slot映射须保持3个独立policy seed，不能把9个配置当9种初始化。

T3的 `t3_taskp.py freeze/materialize-final/matrix` 负责新Task P正式清单；
完成这些入口不等于已经执行全部oracle/位置基线或完成Task P slot runner对接。
T1/T3须在打开final之前核对每个方法、slot、精度和scorer，并补作者Task U版本与自然任务评估。
T2不自行运行这些final命令。本轮主训练完成数仍0/9。

T2验证保留作者32-token query chunking，T3默认whole-query；前缀一致，实际精度gate需核对答案一致，最终采用T3约定。
老checkpoint仍可加载推理；没有v3.1提交日志/来源不符的run不能作为本版训练完成证明。
