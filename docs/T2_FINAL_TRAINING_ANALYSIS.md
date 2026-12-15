# T2 正式训练、三 seed 与内容特征消融分析 · 2026-12-09

**2026-12-15补充：** 本文的原始三-seed数值及结论保持不变。独立同环境L4队列已完成32个
重训run及41664条final，见[新研究结果](T2_L4_REPLICATION_RESULTS_20261215.md)与
[统一方法/主张](T2_METHOD_AND_CLOSEOUT_20261215.md)。新研究未确认shock或投影增益，
不能与本文拼接seed或合并检验；新版本等待T1/T3交叉复核。

**T2.4／T2.5 已完成本版结果分析。** 9 main、3 ablation、3 Task U control 均通过独立 B5 重放。
本报告分析已经冻结并执行的实验，不追加训练、不重选 checkpoint、不新增 final 假设检验。
完整交叉验收见 [B5 记录](T2_B5_REVIEW_20261209.md)；正式显著性与负面结果沿用
[T3 final 分析](T3_FINAL_RESULTS.md)。这不表示共同论文和提交包已经完成。

## 1. 数据、预算和统计单位

- 训练器 `group-loo-prefix-v3.1`；冻结 Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，CUDA BF16，控制器 FP32。
- 15 run 各 48 更新 × 8 case group × 4 rollout = 1,536 rollout；总计 720 更新、23,040 rollout。
- 每个 run 使用 256 个独立训练 context、384 个 case group；重复采样和组内 4 个 rollout 都不是额外独立题目。
- policy seed 为 7917、15511、29009。同 seed 的三种 main 设置共享初始化、数据顺序及共同预算；内容消融按同 seed 配对。
- validation 为每任务固定的 24 题 × `fixed_448`／`id_shock`；更新 0、8、16、24、32、40、48 重复评估。
  每轮是 48 次执行、24 个独立 case，七轮也不是 168 道独立题。
- `best.pt` 只从已训练的 ID-validation checkpoint 中选取；精确平局取最早更新，initial 单列，final early/late 不参与选择。
- 下文 `±` 均为三个 policy seed 的样本 SD，不是标准误或置信区间。ID-selected 分数存在 validation 选择偏差，不能当作泛化估计。

输入与输出逐文件 SHA、可读 CSV 和两张图在 [分析产物](../artifacts/t2_final_20261209/summary.json)。
分析程序不读取 GPU 模型，也不改动训练源码或冻结的 analysis spec。

## 2. 训练与 ID-validation

所有数值为百分数，proxy 仍是保留证据的代理回报，**不是生成式 EM**。
proxy 前／后分别取最初和最后 8 次更新的等权平均，只用于描述训练过程；不同训练容量分布下的 proxy 不能直接排名。

| 组别（各3 seed） | 初始 ID EM | selected ID EM | 更新48 ID EM | proxy 前8 → 后8 | 非常数回报组比例 |
|---|---:|---:|---:|---:|---:|
| P fixed | 53.47 ±21.28 | 89.58 ±5.51 | 88.89 ±6.36 | 50.46 → 82.06 | 95.40 |
| P episode_random | 53.47 ±21.28 | 87.50 ±5.51 | 86.11 ±6.70 | 49.89 → 77.57 | 96.53 |
| P shock | 53.47 ±21.28 | 87.50 ±5.51 | 84.03 ±1.20 | 54.33 → 80.73 | 92.80 |
| P shock，投影特征屏蔽 | 39.58 ±22.53 | 88.89 ±1.20 | 88.19 ±1.20 | 52.56 → 78.12 | 93.49 |
| U fixed control | 40.28 ±14.78 | 56.25 ±4.17 | 56.25 ±4.17 | 55.60 → 65.03 | 97.05 |

![九组主训练曲线](../artifacts/t2_final_20261209/main_learning_curves.png)

三种 P 设置的 selected ID EM 相对初始化平均增加 36.11／34.03／34.03 pp。
这与代理回报上升共同支持存在学习信号；熵下降或参数改变本身不构成质量结论。
各 run 的非常数回报组占比为 90.36%–97.66%，没有整次更新全部 group 均零优势的情况；严格审计还逐组重算了 leave-one-out 优势。
main 的归一化动作熵均值从前8次的 0.971／0.970／0.986 降至后8次的 0.721／0.755／0.667（fixed／episode_random／shock）。

曲线不是单调改进：shock seed15511 在更新8达到 ID EM 93.75%，到更新48为83.33%。
其正式推理 checkpoint 仍按事先规则选择更新8；不能因看过 final 后改选更新48，也不能宣称48更新必然优于短训。
selection 的时点差异和24题验证集的局限都保留，不重新调训练时长。

| Run | 初始 ID EM | selected ID EM | selected update | 更新48 ID EM |
|---|---:|---:|---:|---:|
| `main-fixed-s7917` | 29.17 | 87.50 | 48 | 87.50 |
| `main-fixed-s15511` | 62.50 | 95.83 | 48 | 95.83 |
| `main-fixed-s29009` | 68.75 | 85.42 | 32 | 83.33 |
| `main-episode_random-s7917` | 29.17 | 83.33 | 48 | 83.33 |
| `main-episode_random-s15511` | 62.50 | 93.75 | 48 | 93.75 |
| `main-episode_random-s29009` | 68.75 | 85.42 | 32 | 81.25 |
| `main-shock-s7917` | 29.17 | 83.33 | 48 | 83.33 |
| `main-shock-s15511` | 62.50 | 93.75 | 8 | 83.33 |
| `main-shock-s29009` | 68.75 | 85.42 | 48 | 85.42 |
| `ablation-shock-s7917` | 20.83 | 89.58 | 16 | 89.58 |
| `ablation-shock-s15511` | 64.58 | 89.58 | 8 | 87.50 |
| `ablation-shock-s29009` | 33.33 | 87.50 | 16 | 87.50 |
| `control-fixed-s7917` | 56.25 | 60.42 | 48 | 60.42 |
| `control-fixed-s15511` | 37.50 | 56.25 | 40 | 56.25 |
| `control-fixed-s29009` | 27.08 | 52.08 | 8 | 52.08 |

Run 名省略共同的 `v3-` 前缀。全部逐次梯度、proxy、熵与验证分数见
[per-run](../artifacts/t2_final_20261209/per_run.csv)、
[learning](../artifacts/t2_final_20261209/learning_curves.csv)、
[validation](../artifacts/t2_final_20261209/validation_curves.csv)。

## 3. 三 seed 的 final 表现

仅把冻结 T3 分析中的早降／晚降分数**先在每个 seed 内平均**，再报告三 seed 的均值和样本 SD。
没有用这些结果重选设置，没有增加设置之间的显著性检验，也不把三 seed × 96 case 当独立样本。

| Task / 策略 | seed7917 | seed15511 | seed29009 | 均值 ± seed SD |
|---|---:|---:|---:|---:|
| P fixed | 80.73 | 91.67 | 76.56 | 82.99 ±7.80 |
| P episode_random | 83.33 | 92.19 | 80.21 | 85.24 ±6.21 |
| P shock | 80.21 | 89.06 | 79.69 | 82.99 ±5.27 |
| P shock，投影特征屏蔽 | 84.90 | 88.54 | 84.38 | 85.94 ±2.27 |
| U fixed control（在U上） | 59.38 | 52.08 | 53.12 | 54.86 ±3.94 |

各 seed、各任务、early／late／fixed_448 的完整数值见 [final_per_seed.csv](../artifacts/t2_final_20261209/final_per_seed.csv)。
三个 main 设置都达到较高的 Task P 准确率，但本实验**没有证明 shock 设置优于 fixed 或 episode_random**。
shock 的 early-minus-late 差值为6.94pp，fixed为11.11pp，episode_random为5.90pp；这是描述性结果，不能升级成冲击鲁棒性的显著优势。

## 4. 聚焦消融与负结果

![消融及Task U曲线](../artifacts/t2_final_20261209/ablation_control.png)

本次冻结消融屏蔽16维 value-content projection 特征，保留 K/V RMS、位置、容量／历史等特征。
它不是“完全无内容”的策略，也不是容量变化／历史特征消融。
训练预算、共同 policy seed、LLM、数据和选择规则保持一致；输入被屏蔽后，初始化函数的分数可以不同，因此不直接用两组“相对各自初始化的增幅”作为因果效应。

沿用预先冻结的 Holm 家族，P shock full-minus-masked = **−2.95pp，95% CI [−9.03,+3.30]，p_Holm=0.3246**。
未检测到投影内容特征的收益；不能称为投影特征必需、不能断言删除它更好，也没有建立两者等效。

U control 的 proxy 与 ID-validation 虽有改善，final 相对 `sink_recent` 仍为 **−9.20pp，95% CI [−15.45,−3.30]**。
均值低于基线，±5pp 等效性未建立；区间跨越−5pp，不能断言劣势确定超过5pp。
SQuAD 的 Task P 策略低于启发式；本实验不支持自然问答迁移优势。
这些有效的负结果不意味着工程验收失败，也不触发看过 final 后的重训／奖励修改。

## 5. 容量、公平性与结论边界

main 三设置的名义 token 加权平均容量均为448；实际 prefix token 加权驻留量分别为
fixed **364**、episode_random **358**、shock **312**。动态删除不可恢复，加上前缀逐步填充，名义容量相同不等于实际占用相同。
content-masked shock同为312，U fixed同为364。不能把 main 设置差异解释为实际显存使用完全相同下的纯训练分布因果效应。
GPU物理KV与进程峰值、控制器／删除开销另见 [T1成本报告](T1_FINAL_DELIVERY.md)；本报告不宣称推理加速。

T3的既定检验支持 Task P shock 相对 validation 选定 random 基线约+48.6pp，
相对同 seed 未训练初始化约+38.4pp；case bootstrap 的区间条件于这三个训练 seed，不能替代更多 seed 的不确定性。
bootstrap尾部计数为0时保留“经验估计0”的有限模拟分辨率说明，不写精确 p=0 或未经支持的 p 上界。

## 6. 复现与完成标准

先按 [T1复现说明](T1_REPRODUCTION.md) 恢复同一 release，再执行：

```bash
python tools/t2_training_analysis.py --output artifacts/t2_final_20261209
```

严格journal／检查点审计须在兼容Windows/PyTorch环境运行，不能因平台投影再生差异放宽loader。
CSV聚合和绘图可在普通CPU环境执行。分析输入hash绑定原始日志、配置、三份索引、T3 analysis/spec。
复现图像的压缩字节可随Matplotlib平台变化；数值表与统计语义必须相同，原发布图仍按其原SHA验收。

T2.4通过标准：9/9 main完整、每组48更新／1536轨迹、三seed覆盖、严格重放通过、ID选择规则正确、曲线和逐seed结果可复算。
T2.5通过标准：3/3预先冻结的投影特征消融完整、同预算与seed配对、mask语义可核验、原假设检验与负结果如实报告。
显著性或正向收益不是工程完成的附加门槛。
