# T2 独立 L4 重复实验：训练、消融与final结果 · 2026-12-15

**T2收尾完成，等待T1/T3复核。** 32/32训练run、1536/1536已提交更新及41664/41664正式
评估均完成。独立逐条重评分、精确检验与辅助区间复算一致；三项主要比较均未获支持。
方法见 [T2方法段落](T2_METHOD_AND_CLOSEOUT_20261215.md)。

## 1. 研究版本与完成范围

| 项目 | 值 |
|---|---|
| 实际执行源码 | `a3ada0f35d72ee586b7b94f8ed0506a0ef47aed7`，研究代码及两提交Git bundle已保留 |
| 父T3计划 | `sha256:b47af8a0297706d35ec6f4cdd9a2b54d1daa5f1fa77b038efb0bb0c3bf1b22f5` |
| 独立L4计划 | `sha256:8f6384790503ca8f6dc94b8f43ee63ac450a8d1dfd645a8d8a66060c163c5c2d` |
| 模型/运行 | 固定Qwen3-1.7B revision；LLM BF16、控制器FP32；单卡NVIDIA L4 |
| 训练 | 24 main+8 projection-masked；每run48更新/1536 rollout；合计49152 rollout |
| final | 192题、六轨迹、8配对seed、四个启发式及full-cache参考；41664运行 |
| 分层 | first/middle/last各64题 |
| 结束/停机 | 纽约时间12月15日11:31完成验收，11:33停机回执`TERMINATED` |

原计划要求12个旧检查点逐字节复用；本次32个均为同环境L4重训。12月14日在新final结果
出现前获得独立队列授权，新入口[`t3_l4_replication.py`](../scripts/t3_l4_replication.py)将32个
文件全部锁定为精确SHA，并在preflight/run/score/check/analyze前验证授权、父文件和派生计划。
原运行器/父计划不变，拒绝替换文件的旧检查仍通过。该修订不是重标记旧检查点。
原生分析的`new_seeds`字段沿用父matrix的种子ID分组，不表示只有五个seed的文件在L4重训；
实际32个文件全部属于本次L4队列。

原RTX5070三-seed研究与本次L4研究分别报告；不能把观察差异单独归因于硬件或合并p值。
原研究的Task U/SQuAD负结果继续见[T3原结果](T3_FINAL_RESULTS.md)。

## 2. 八-seed训练诊断：validation不是final

下表为8个policy seed的均值±样本SD，百分数。selected取相同24题、两条ID schedule的
六个已训练候选最大值；这些分数含选择乐观偏差。proxy前/后为最初/最后8次更新均值，非EM。

| 组 | 初始ID EM | selected ID EM | update48 ID EM | proxy前8→后8 | 非常数回报组比例 |
|---|---:|---:|---:|---:|---:|
| fixed | 41.67±20.29 | 85.16±6.63 | 84.38±4.72 | 47.50→79.32 | 94.95% |
| episode_random | 41.67±20.29 | 83.59±6.53 | 83.07±6.14 | 48.10→75.98 | 94.56% |
| shock | 41.67±20.29 | 86.72±7.13 | 86.46±7.22 | 53.59→80.13 | 93.52% |
| projection_masked | 34.11±16.02 | 90.89±2.21 | 90.36±1.91 | 52.36→77.69 | 94.95% |

![L4训练诊断](../artifacts/l4_replication_20261214/report/training_diagnostics.png)

validation阴影是seed SD，不是CI；不同训练容量分布中的proxy不构成共同排名指标。
masked在ID验证上较高，而final均值低于full shock，说明选择集诊断不能替代独立测试。
这是描述性观察，不在看到final后修改mask、奖励、训练长度或选择规则。

32组[原始轻量日志](../artifacts/l4_replication_20261214/training/)及
[逐run表](../artifacts/l4_replication_20261214/report/per_run.csv)可复算选择时点和诊断。
它们验证日志/配置层；完整checkpoint/journal严格审计已在执行机记录，不由轻量日志冒充重放。

## 3. 独立final质量表

各策略先在六轨迹内等权，再平均192题和8个seed；±为seed样本SD，不是SE或CI。
启发式每题/轨迹只执行一次，full-cache每题只执行一次，没有把重复参考当额外seed。

| 方法 | final EM (%) | 计数 |
|---|---:|---:|
| fixed | 84.84±2.24 | 7819/9216 |
| episode_random | 84.61±3.29 | 7798/9216 |
| shock | 86.63±2.66 | 7984/9216 |
| projection_masked | 85.43±2.97 | 7873/9216 |
| sink_recent | 43.92 | 506/1152 |
| k_norm | 45.57 | 525/1152 |
| random | 40.02 | 461/1152 |
| position_prior | 40.54 | 467/1152 |
| full_cache（参考） | 96.88 | 186/192 |

六个full-cache错题也全部保留，未按参考是否答对筛题。启发式差距是描述性结果，
本轮预设确认性家族只有下一节三项比较。

## 4. 三项主要比较

| 比较（a−b） | 差值pp | 辅助95%区间pp | 精确p | Holm p | 预设主张 |
|---|---:|---:|---:|---:|---|
| shock−fixed | +1.79 | [+0.12,+3.55] | 0.0546875 | 0.1640625 | 未获支持 |
| shock−episode_random | +2.02 | [+0.10,+4.18] | 0.0703125 | 0.1640625 | 未获支持 |
| full shock−projection_masked | +1.20 | [−4.12,+6.27] | 0.4375000 | 0.4375000 | 未获支持 |

![三项主要比较](../artifacts/l4_replication_20261214/report/primary_contrasts.png)

独立复核从raw答案重建`[8,192,6,4]`二元张量，以每seed的整数正确数差枚举256种符号组合，
极端组合数分别为14、18、112；独立Holm实现得到同一校正p值。
冻结统计程序的10000次配对crossed seed/case bootstrap也从重评分张量重新计算，区间一致。

主检验单位是8个配对训练seed。前两项未校正的近似bootstrap区间下界略高于0，
不能替代精确seed检验及Holm家族。shock优势需要前两项同时正向且校正p<0.05，
投影增益需要第三项满足该标准，均未达到；不作等效/无效结论。

原投影消融为−2.95pp、区间跨0，本次为+1.20pp、区间也跨0；两研究均未确认增益，
方向不一致也不能被写成两队列统计等效。逐seed、逐轨迹只作描述性展示。
既有[固定状态特征probe](T2_SUPP_DESIGN_20261210.md)的可解码性是表示层诊断，不能代替
在线策略增益或“策略使用了投影信息”的因果证据。

## 5. 完整性、执行与费用

- 原始预测、评分、分析及回传包SHA均匹配；41664行独立重评分，分歧0。
- 缺失0、重复0、缺seed单元0、同slot多检查点0、分层不一致0；所有行均为final且单次成功。
- 32个精确检查点与已验收训练索引一致；capacity/驻留轨迹、prefix冻结边界全部通过。
- 训练前后均`PASS after 1536`；LLM/投影/训练冻结源码与配置未改。
- 一个run恢复u28→u29–48，其他31个完成run/1860文件及原28更新提交保留。
- 推理阶段约12小时47分；总开机约12小时53分，计算及同期磁盘费用估算13.06美元，
  未计优惠/税费；批准预算20美元、最长17小时。保留磁盘另继续计费。
- 短暂监控连接断开已恢复，没有任务错误；旧计划拒绝测试返回1是预期检查。
- 停机结论来自执行后保存的GCP回执；本次CPU复核不声明重新查询云端状态。

[独立复算记录](../artifacts/l4_replication_20261214/closeout/independent_review.json) ·
[原生分析](../artifacts/l4_replication_20261214/closeout/final_analysis.json) ·
[训练诊断汇总](../artifacts/l4_replication_20261214/report/summary.json) ·
[交付清单](../artifacts/l4_replication_20261214/closeout/publication_manifest.json)

## 6. T1/T3的CPU复核入口

科学数据包经owner单独批准，已上传到[协作者草稿Release](https://github.com/hennyi-yin/r1-kv-retention/releases/tag/untagged-021d0bb37b43b0cd9f42)，
未公开发布。具有该仓库相应权限的协作者（包括T1/T3，不限二人）可以下载。
GitHub服务端digest与本地SHA一致；已用下述获取入口下载同一包并完成41664行CPU复算，分歧0。
共享范围、包SHA及稳定asset API入口记录在交付清单与PR正文。
包内保留全部raw/scored、输入/标签、计划、索引和源码重建材料；云账户/网络信息及认证日志不发布。
大体积预测不进入Git历史。训练完整checkpoint/journal仍在原恢复交付中，T1可核对其原始SHA。

Python3.11+，统计/获取/绘图使用NumPy、requests、Matplotlib。统计复算不加载LLM，也不需要CUDA；
运行完整现有策略测试另需项目依赖与CPU PyTorch：

```bash
# 先checkout本PR #25；已有GitHub凭证的协作者可获取draft附件并直接复核
python tools/t2_l4_review.py --fetch --output results/l4_peer_review/independent_review.json
# 或对已经下载的同一包复核，无需网络
python tools/t2_l4_review.py --archive /path/to/r1-l4-scientific-review-20261215.tgz \
  --output results/l4_peer_review/independent_review.json
python tools/t2_l4_report.py --output results/l4_peer_review/report
# 策略/数据CPU测试另需项目依赖；使用同一revision的本地分词器缓存
export R1_MODEL_DIR=/path/to/Qwen3-1.7B-70d244c
export R1_TOKENIZER_DIR="$R1_MODEL_DIR"
python -m pytest tests/test_l4_replication_binding.py tests/test_t2_l4_closeout.py \
  tests/test_t3_supp.py tests/test_t3_supp_eval.py -q
```

复核入口先验证95MB级科学包的SHA，再安全解压到临时目录，核对输入/标签/源码/模型绑定、
逐条重评分、完整覆盖、32槽位及全部统计。`--artifact-root`可读取已解压目录；此模式不声称
验证原压缩包字节。report命令从仓库160个精确日志文件重建训练/选择诊断、final表和两张图。
PNG字节可能随绘图库平台变化，数值及统计语义应一致。

T1复核运行/训练/资源口径；T3复核评分、三项检验及论文措辞。通过后合并，论文提交仍需共同验收。

本次完整CPU回归在锁定分词器及SHA验证后的SQuAD缓存下为**341 passed、0 skipped**；
唯一warning来自重复ZIP故障注入。见[本轮测试记录](../artifacts/l4_replication_20261214/closeout/cpu_review_tests.json)。
