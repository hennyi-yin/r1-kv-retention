# T2 执行报告 · 更新至 2026-12-01

## 最新：T3协议兼容与三设置短训

已完成T2.1–T2.3的prefix-v2兼容实现和真实Qwen/MPS/FP16短训，见[2026-12-01验收报告](T2_T3_MILESTONE_20261201.md)。先记录原prompt格式失败，再用T3建议的Code提示在独立目录重新验收：每组16条/2更新，strict正奖励fixed 6/16、episode_random 10/16、shock 9/16，格式失败均0，三checkpoint审计通过。初始与训练后ID validation均58.33%，没有观察到短训学习增益。

62项原目录测试通过；独立T3 base合并目录回归与真实外部case接入通过。旧Colab结果、原prompt开发结果与最终Code提示版保持独立。T2.4九个正式checkpoint仍0/9，T2.5可选消融暂缓，完整项目M2/M3尚未完成。

## 历史更新：Colab t2-v1 pilot 已归档完成

已在用户的 Colab Tesla T4 会话完成独立运行 `t2_m2_retry_n3e0oy42`：Qwen3-1.7B/FP16，三设置各96条训练、12次更新，随后完成32个配对validation case、四条schedule、七种策略共896次评估。原先丢失文件的历史页面输出未混入此次结果。

完整包 `t2_m2_retry_n3e0oy42_complete.zip` 已下载、CRC及SHA256校验并在项目备份。本地重新加载三个checkpoint审计通过，case/预算/scorer/hash检查通过。详细数值、学习曲线和解释见 **[Colab M2结果分析](T2_COLAB_M2_RESULTS_20261115.md)**；证据在 `evidence/t2_colab_20261115/`。用户保留这一完整包即可，无需额外阶段包。

当前结论：工程链路通过；shock相对episode_random的主要OOD差值仅+1.5625pp，尚无稳定RL优势证据；early/late差值更明显，但仍是单seed、32题、复用validation的探索性结果。**T2训练与validation pilot完成，不代表完整项目M2完成。** 自然任务、T1系统profiling、样本量冻结和九次主实验仍待执行。

## 历史快照：首次本地执行（2026-11-15，Colab重跑之前）

以下保留最初本机诊断的过程、数值与当时状态。文中“尚未运行Colab”“96条未完成”等仅指该历史时点；当前状态以上述更新及独立Colab结果报告为准，MPS/CPU数据不并入Colab比较。

### 当时的结论与里程碑状态

已交付T2完整实验协议、M1/M2执行方案、可复用策略/训练接口、三pilot与九主运行候选配置，以及Colab执行材料。已经真实运行了CPU训练链路诊断、Qwen缓存工程检查和三种设置的本机真实Qwen极短训练。

**没有将完整M2或九主运行标为完成。** 真实Qwen极短训练每设置只有8条/1更新，用于集成检查；原定M2的96条/12更新、32条validation配对表、T3自然任务和T1系统成本尚未完成。Colab笔记本已生成并验证格式，但尚未在用户的Colab GPU运行；没有购买远程GPU资源。

| 对象 | 当前状态 | 完成还需要什么 |
|---|---|---|
| M1 T2协议/配置 | 本地材料与接口检查就绪 | T1/T3签收实际runtime、split、scorer |
| M2 CPU链路 | 三设置均通过 | 仅诊断，不计作语言模型实验 |
| M2 Qwen工程gate | Apple MPS/FP16通过 | Colab/CUDA目标环境须重新执行同门槛 |
| M2真实短训练 | 三设置各8条通过完整性检查 | 不能代替96条pilot与任务质量比较 |
| 完整M2 | 未完成 | 真实96条×3、对照表、自然任务、成本与功效冻结 |
| M3 | 九配置已声明，0/9正式完成 | 运行与评估全部九checkpoint |

## 1. 环境与版本

- 仓库基线：`a44dc3d7a0353b7ce4ff0636f26a0df3251907b3`；新增改动仍在本地，未提交/推送。每个运行manifest保存实际源码hash，不能仅凭基线commit复现本次新代码。
- 本机Mac，24GiB统一内存；Python3.12.2、PyTorch2.7.0、Transformers4.57.6；项目独立`.venv-mps`环境。原型默认Python3.8不适合作为本次运行解释器。
- CUDA不可用；进一步核对设备访问后Apple MPS可用，BF16矩阵预检也可执行。因此最初“CUDA预检阻断”不应被解释为Mac没有GPU。
- Qwen3-1.7B固定revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。真实训练使用MPS/FP16冻结LLM，FP32控制器。模型保存在`models/huggingface/`，不属于源代码交接包。
- 当前Colab优先作为免费GPU试验路线。Colab是平台，NVIDIA是芯片厂商；T4分支采用FP16。资源/额度和完整队列时长尚待Colab实测。

## 2. 已通过的本地检查

`.venv-mps/bin/python -m pytest tests/test_t2_protocol.py -q`：**25 passed**。源码语法编译通过；Colab笔记本通过`nbformat.validate`，全部7个代码单元格可解析。

检查覆盖：不同长度与末尾partial chunk的early/late累计预算配对；三设置九job的预算与seed；合法块保护与物理存储缩小；容量恢复不复活；动作RNG与全局RNG隔离；隐藏target改变不改变动作轨迹；梯度方向；容量变化特征置零消融；checkpoint hash/有限权重/backend校验；拒绝覆盖已存在目录；缺失主运行不能被标为完成。

证据：[verification.txt](../evidence/t2_2026-11-15/verification.txt)。

## 3. CPU实体张量诊断

后端`tensor_diagnostic_NOT_LLM`，固定长度704。使用真实块淘汰函数和`index_select`，但没有语言模型，reward仅是目标token存活。下表数值不是EM，也不能用于RL优于baseline的论证。

| 设置 | 训练episode / 更新 | 正回报 | controller delta L2 | token加权平均容量 | 完整性 |
|---|---|---|---|---|---|
| fixed | 96 / 12 | 38 / 96 | 0.094337 | 384.000 | 通过 |
| episode_random | 96 / 12 | 41 / 96 | 0.097641 | 384.000 | 通过 |
| shock | 96 / 12 | 49 / 96 | 0.108688 | 384.000 | 通过 |

三运行均梯度有限、诊断对象权重冻结且hash一致、checkpoint重载logits相同。独立可观测两动作bandit的好动作概率从0.604401升到0.999559，仅验证优化方向，不是KV任务结果。未训练validation=0.5，训练后部分设置下降，说明“参数更新通过”绝不等于“学到了更好策略”。

证据：[cpu_summary.json](../evidence/t2_2026-11-15/cpu_summary.json)。原始日志和checkpoint在`results/t2_cpu_m2_release_20261115/`。

## 4. 真实Qwen工程检查

初期MPS/BF16探索试验中，compact-vs-mask的max JS=0.028525，高于既定0.001阈值，因此停止，未以该精度继续训练。该探索运行期间有代码编辑，不作为当前release的完整源码provenance证据；原始数值另存，不能称作CUDA或Colab结论。没有放宽验收阈值。

随后以当前固定源码、MPS/FP16重跑完整gate：

| 检查 | 实测 | 原阈值 | 状态 |
|---|---|---|---|
| 无淘汰chunk-vs-full max JS | 8.36e-8 | <.001 | 通过 |
| 压缩-vs-同状态mask max JS | 0.000139941 | <.001 | 通过 |
| 未来token扰动对前缀max JS | 0 | <.001 | 通过 |
| 三项argmax一致率 | 全部1.0 | ≥.95 | 通过 |
| 物理KV存储 | 28.00 → 10.28 MiB，256 → 94位置 | 确实缩小 | 通过 |
| pre-drop/post-append、query/decode cap、不复活 | 三schedule×recent/policy/full | constrained路径满足 | 通过 |

full-cache在三个schedule上对同一个验证case回答正确，这仍然只是**一个独立问题**，不能写成3题可回答率，也不代替32条验证的任务检查。9条gate episode耗时约2.1–13.8秒，包含首次warm-up差异，不是部署延迟或正式吞吐基准。

MPS日志中的allocated memory是当前分配，不是峰值。未生成CUDA峰值显存表；T1资源验收仍待完成。

证据：[工程指标](../evidence/t2_2026-11-15/mps_fp16_engineering.json)、[完整gate及source hashes](../evidence/t2_2026-11-15/mps_fp16_gate.json)、[gate逐episode日志](../evidence/t2_2026-11-15/mps_fp16_gate_episodes.jsonl)。

## 5. 真实Qwen三设置极短训练

在同一MPS/FP16模型上运行，每设置8条train、batch8、1更新；2条相同validation×2个schedule，在初始化与更新后各评估一次。总共24条训练episode及24条validation执行，训练题目是各设置共享的8个case，并非24个独立任务。目标位置只覆盖前8个位置，不能作任务质量或泛化结论。

| 设置 | 训练episode / 更新 | 训练正回报 | controller delta L2 | token加权平均容量 | 时长含validation/检查 | 完整性 |
|---|---|---|---|---|---|---|
| fixed | 8 / 1 | 1 / 8 | 0.035825 | 384.000 | 87.7秒 | 通过 |
| episode_random | 8 / 1 | 2 / 8 | 0.035800 | 384.000 | 79.0秒 | 通过 |
| shock | 8 / 1 | 1 / 8 | 0.035822 | 384.184 | 68.0秒 | 通过 |

三运行均验证真实LLM全部冻结、无梯度、权重SHA256前后一致；策略梯度和参数有限、参数发生更新、checkpoint重载logits相同。2条validation的平均回报在初始化和训练后均为0；训练正回报不能证明策略改善。这些是集成检查，不进行显著性检验。

实际长度约695；shock的奇数长度预算离散效应已记录，平均384.184而非假称精确384。early/late配对仍有完全相同的低谷token数与累计预算。

证据：[real_mps_smoke_summary.json](../evidence/t2_2026-11-15/real_mps_smoke_summary.json)，细节在`evidence/t2_2026-11-15/real_smoke/`。本机best/final checkpoint在`results/t2_real_mps_smoke_20261115/`，未作为正式M2checkpoint。

## 6. 交付和后续执行

- [完整T2实验协议](T2_EXPERIMENT_DESIGN.md)：唯一主对比、训练公平性、POMDP、统计与功效、负结果处理、T1/T3衔接。
- [M1/M2执行细则](T2_M1_M2_PLAN.md)：候选时间表、三96条pilot与九主配置、验收和复现命令。
- [Colab指南](T2_COLAB_GUIDE.md)与[执行笔记本](../notebooks/T2_M2_Colab.ipynb)：GPU/精度检测、上传源包、gate、训练、配对validation与输出下载。
- `configs/t2/v1/`：BF16候选三pilot+九main；FP16应通过`--precision fp16 prepare`新建同预算矩阵。`configs/t2/local_smoke_fp16/`仅是本次8条集成检查配置。

建议下一步在Colab选择GPU，上传笔记本和随附源代码ZIP，运行真实96条×3及32条validation配对表。当前没有在用户Colab上传项目或启动GPU任务。T1/T3仍需签收环境和scorer、接入自然QA与多random动作seed、测GPU成本，并按真实运行时间冻结样本量。最终test未打开；九主运行保持未完成状态。

项目minimum deliverable的正式表格、timing图、自然任务结果，必须等对应真实输出完整后生成。当前不以符号结果、单case gate或极短训练冒充这些成果。
