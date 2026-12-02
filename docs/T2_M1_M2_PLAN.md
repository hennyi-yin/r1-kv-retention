# T2 M1 / M2 实验执行细则

> 2026-12-01：本页保留最初t2-v1执行计划。当前T3兼容入口、严格评分、prefix冻结和Code提示候选见[T2/T3兼容规则](T2_T3_COMPATIBILITY.md)；不要用本页旧命令混跑新版结果。


日期使用项目组当地日期；M1 **2026-11-17（周二）**，M2 **2026-11-24（周二）**。总体研究方案见 [T2_EXPERIMENT_DESIGN](T2_EXPERIMENT_DESIGN.md)。截至2026-11-15的真实执行状态见 [T2_EXECUTION_REPORT](T2_EXECUTION_REPORT.md)。

## M1：协议、接口与交接

| 编号 | 要执行的工作 | 保存证据 | 验收条件 |
|---|---|---|---|
| M1.1 | 明确唯一主要对比、POMDP、query-late信息边界、二值奖励与checkpoint规则 | 总体方案§1–2、§6 | 不把未来query、gold、未来容量传给policy；T1/T3确认 |
| M1.2 | 生成三pilot/九main候选配置；独立policy/action/data/schedule seed | `configs/t2/v1/*.json`及manifest | 三设置case与更新量相等；3独立seed；无配置缺项 |
| M1.3 | 构造early/late完整token计划，包括最后不完整chunk | protocol单测和schedule统计 | min/max、低谷token、分块与累计容量成对完全一致 |
| M1.4 | 固定feature顺序、动作mask、checkpoint与输出字段 | `scripts/t2/`、方案交接表 | state_dict可严格加载；backend不能混淆 |
| M1.5 | 任务数据对接与协议签收 | T3最终split/scorer manifest；T1 runtime gate | synthetic-v2只是候选，不代替T3自然任务；签收前标待集成 |
| M1.6 | 机器预检与运行队列评估准备 | preflight.json | 缺设备/依赖时明确阻断真实运行，不伪造M2完成 |

本地协议与张量检查可先执行，不依赖下载Qwen：

```bash
# 在仓库根目录运行；选择已安装PyTorch的Python。
python scripts/t2_run.py prepare --output configs/t2/new_protocol
python -m pytest tests/test_t2_protocol.py -q
python scripts/t2_run.py preflight --output preflight.json
```

仓库已提供 `configs/t2/v1`，正常复现不需要再次生成。prepare与运行均拒绝覆盖已有目录。preflight缺CUDA/BF16时退出码2，属于可审计的环境阻断，不是算法失败。

M1最终完成需要T1/T3确认实际环境/数据/scorer约定；T2自己编好接口不等于跨组签收。

## 算力选择：不要求自建服务器

**当前优先路线：先用Google Colab免费GPU做M2。** Colab是运行平台，NVIDIA是GPU厂商，两者不是二选一。执行笔记本为 [T2_M2_Colab.ipynb](../notebooks/T2_M2_Colab.ipynb)，同时上传本次交付的代码ZIP；本地改动尚未推送到GitHub，不能仅clone旧main来代替。Colab上的真实运行需要用户打开笔记本并选择GPU；当前尚未启动用户的Colab会话。

笔记本检测GPU计算能力：原生BF16可用则BF16，否则FP16（如T4）。控制器始终FP32。每种精度都必须重新过真实模型gate，数据、checkpoint和scorer同版本；不能混合FP16与BF16主结果。Colab使用当前预装PyTorch（至少2.6）和锁定Transformers4.57.6，版本写入元数据；若与原环境不同，需以gate证据重新验收，不声称已复现原CUDA版本。

T4的多精度能力见[NVIDIA官方T4资料](https://www.nvidia.com/en-us/data-center/tesla-t4/)，Ampere引入原生BF16见[NVIDIA架构指南](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)。免费资源不保证，若排队/额度不足再评估付费或租用，无需先为远程服务器充值。

Colab笔记本依次执行：环境预检 → 上传代码 → 生成匹配精度配置 → 真Qwen工程gate → 三设置训练 → 完成性审计 → 配对validation表 → 下载输出。baseline只跑一份；全部validation共896条episode。结果默认在临时会话，退出前下载ZIP；可自行启用可选Drive保存。单个未完成job暂不支持中途恢复，不能保证断开后继续；已完整保存的job可在后续launcher中按manifest核验复用。

2026-11-15进一步核查，这台Mac具备24GiB统一内存，可在有设备访问权限的运行环境使用Apple MPS。原先CUDA预检不通过不等于Mac没有GPU；受限执行环境也可能看不到MPS。BF16矩阵预检通过后，真实cache数值等价检查仍失败；随后以FP16通过原阈值的完整工程gate，并完成三设置各8条真实训练集成检查。详细数值见执行报告。没有把这个极短检查当成完整M2。

用户提供的云平台配置中，选 **RTX4090 24GB × 1、Ubuntu22.04、普通12核/32GB、100GB数据盘**，系统盘200GB。截图所示45元/天、先选1天是初始pilot配置，不是对完整九运行工期的保证。预装PyTorch2.4只是起点，创建后在项目独立环境安装/核验项目需要的版本与CUDA/BF16支持；不直接把预装版本当作已经验证的环境。平台价格与供给以实际下单页面为准，不在本地任务中自动购买。

主实验优先使用统一CUDA环境。若改用MPS完成主实验，需三种设置全部使用同一后端重新运行，提前冻结数值精度和统计口径；不同硬件结果分开报告。MPS当前分配内存不能冒充CUDA峰值显存，T1必须明确记录缺失或采样方法。

本地MPS预检与候选工程检查命令：

```bash
python scripts/t2_run.py --device mps --precision fp16 preflight --output mps_preflight.json
python scripts/t2_run.py --device mps --precision fp16 gate --output results/t2_mps_gate_run01
```

Apple GPU支持依据见[Apple官方PyTorch说明](https://developer.apple.com/metal/pytorch/)；Colab也可作为获取GPU的候选，但[官方明确说明资源和GPU型号不保证](https://research.google.com/colaboratory/faq.html)，仍需先跑项目preflight。

## M2-A：本地训练链路诊断（可立即执行）

```bash
python scripts/t2_run.py smoke --output results/t2_cpu_m2_run01
```

三种设置各96条episode，batch8，共12更新；共享32条validation × 两种schedule，每4更新验证一次。所有张量都在CPU。复用原型的真实`index_select`块淘汰函数，不下载或运行Qwen。

| 检查 | 通过规则 | 不通过时处理 |
|---|---|---|
| 更新数/梯度 | 每设置12更新；loss/梯度/参数有限 | 修实现后新目录重跑三设置 |
| controller | delta L2>0；checkpoint reload logits逐元素一致 | 不允许继续GPU训练 |
| 冻结对象 | frozen/no-grad，前后参数hash一致 | CPU只能确认诊断对象；GPU须另验真实LLM |
| 容量与删除 | 每chunk pre-drop/post-append满足resident cap；deleted IDs不再出现 | 修环境；旧输出作废 |
| budget | 打印token加权mean和trace；三设置384（诊断长度704） | 不得只看名义预算 |
| 动作/奖励 | 正奖励计数、熵、候选数、位置分布完整记录 | 全零不等于代码必错，先查奖励与信息边界 |
| 正控制 | 可观测两动作bandit好动作概率>.95，且比初始提高>.3 | 排查梯度方向与优化流程 |

**这一步的所有reward都不是语言模型EM，不满足M2真实端到端验收。** 概率上升的bandit是独立优化检查，不能用它替代query-late任务的可学习性。

## M2-B：真实CUDA实验（T1运行、T2校验）

先在CUDA机器按仓库README搭建环境，安装锁定的Transformers。使用经过验证或经新gate验收的PyTorch CUDA版本，在冻结前确定BF16/FP16并保持全部主比较一致。不要设置未经校验的`R1_MODEL_DIR`本地覆盖。

若采用Colab/T4，使用`--precision fp16`重新生成同一矩阵（不是修改已有结果），并在下面所有gate/train/eval命令中加同样的全局参数：

```bash
python scripts/t2_run.py --precision fp16 prepare --output configs/t2/colab_fp16
python scripts/t2_run.py --precision fp16 preflight --output colab_preflight.json
python scripts/t2_run.py --precision fp16 gate --output results/t2_colab_fp16_gate_run01
```

```bash
python scripts/t2_run.py preflight --output gpu_preflight.json
python scripts/t2_run.py gate --output results/t2_gpu_gate_run01
```

gate执行原有position/mask/compaction工程检查，再让recent、policy、full经过shock与early/late OOD。输出当前runtime、eviction与protocol源码hash。代码变更后gate失效，不能复用历史`pass=true`。

gate不以一次full-cache正确就判断整个任务可回答；后面的32条validation full-cache分数由T3审查。真实LLM因果/位置工程门槛沿用原型数值阈值（max JS<.001，argmax agreement≥.95），须由T1结合BF16误差复核，不能把测试阈值反向调到刚好通过。

```bash
python scripts/t2_run.py train --config configs/t2/v1/m2-fixed-s7917.json --gate results/t2_gpu_gate_run01/gate.json --output results/t2_gpu_m2/fixed
python scripts/t2_run.py train --config configs/t2/v1/m2-episode_random-s7917.json --gate results/t2_gpu_gate_run01/gate.json --output results/t2_gpu_m2/episode_random
python scripts/t2_run.py train --config configs/t2/v1/m2-shock-s7917.json --gate results/t2_gpu_gate_run01/gate.json --output results/t2_gpu_m2/shock
```

每个目录必须有：`config.json`、`manifest.json`、`episodes.jsonl`、`learning.jsonl`、`validation.jsonl`、`best.pt`、`final.pt`、`integrity.json`。失败有`failure.json`，不覆盖旧输出。checkpoint包含完整schema/model/backend/config/source/RNG信息，读取时`weights_only=True`，严格验证features、backend和config hash。

按相同32条validation、4个schedule和5种方法生成交接表：

```bash
python scripts/t2_run.py pilot-eval --checkpoint results/t2_gpu_m2/fixed/best.pt --gate results/t2_gpu_gate_run01/gate.json --output results/t2_gpu_m2_eval/fixed --cases 32
python scripts/t2_run.py pilot-eval --checkpoint results/t2_gpu_m2/episode_random/best.pt --gate results/t2_gpu_gate_run01/gate.json --output results/t2_gpu_m2_eval/episode_random --cases 32
python scripts/t2_run.py pilot-eval --checkpoint results/t2_gpu_m2/shock/best.pt --gate results/t2_gpu_gate_run01/gate.json --output results/t2_gpu_m2_eval/shock --cases 32
```

每个eval为 **32×4×5=640条episode**。其中4个非policy方法在三次eval中重复，是对接便利而非三个独立baseline样本。T3合并时应按case/schedule/method去重并核对预测一致性；更省算力的T1 launcher应缓存相同baseline/full reference。full对同case、相同chunk边界在不同schedule下也应一致，不能当新题。

pilot-eval只访问validation，不能用它生成final-test结果。该入口使用synthetic代码scorer；自然QA task/scorer adapter由T3接入并在M2另行验证。

## M2-C：真实pilot验收和样本量冻结

1. 三真实训练均12更新、96case、梯度有限、LLM frozen且hash一致、checkpoint可加载；保存训练前后validation和所有失败。
2. case/schedule/seed/config字段齐全；early/late逐case预算完全相同；query/decode cap与不可恢复删除通过。
3. T3检查32条validation full-cache、各baseline和错误实例；合成任务full-cache若低于90%，先查task/scorer。自然任务至少先核查32条、逐个查看若干预测，再冻结其最终score规则。
4. 记录每设置实际episode秒数、validation开销、初始化/模型下载时间、峰值显存、controller及compaction耗时。计算完整队列，不能据CPU诊断外推GPU速度。
5. 按总体方案§7做5pp的case级功效/精度估算，锁定test数量、source IDs、模型/数据版本、所有checkpoint选择与统计规则。test manifest由T3保存；冻结记录要有时间、配置hash及变更理由。
6. 若奖励全零/无可学习余量，保留负结果，不无上限调参；如确需改变任务、reward或feature schema，在validation阶段升版本，并重新公平跑三设置。
7. 计算受限时先删可选消融、额外schedule/长度；保留三设置×三seed、配对early/late、至少一个小自然任务。若仍不足，在报告中声明未完成项，不勾选完整M2/M3。

M2整体完成还要求T1资源输出与T3自然任务通过；T2的三次真实训练通过也不能代替这两项。

## 向 M3 / M4 交接

`configs/t2/v1/main-*.json`提供九主运行候选配置。T1用同一个`train`入口依次排队，记录运行状态和资源；T2检查九个best/final与完整学习日志；T3使用冻结的正式evaluator加载每个policy，执行独立测试、自然任务和配对统计。

M3截止12月1日；12月8日冻结代码与报告。11月24日前不能确定真实队列时，优先减少可选项。12月9–15日只用于关键修复与提交检查。

九运行完成性可用以下命令审计；T1应按run_id命名各主实验目录。缺失、失败、配置不一致及symbolic checkpoint均不计入真实完成数量：

```bash
python scripts/t2_run.py audit --configs configs/t2/v1 --runs results/t2_main --stage main --output main_audit.json
```
