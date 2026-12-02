# T2：T3兼容实现与短训验收 · 2026-12-01

**本轮完成T2.1–T2.3的兼容实现与真实短训验收，已准备本地合并候选。T2.4九次主训练结果验收仍为0/9，完整项目M2/M3尚未完成。** 此报告对应用户“先按T3协议完成T2兼容”的要求；不将协议文档当作T1/T3已交付的实现。

## 1. 对齐的协议与交付

依据远程T3分支提交 `9a0e7217057c539b28e2a3965692fbbe8433c0cf`，新增`t2-t3-prefix-v2`：

- 严格四位ASCII数字EM，官方non-thinking模板，生成continuation单独评分。
- 仅prefix阶段淘汰；query/decode阶段零策略调用、零淘汰，允许占用超过prefix cap并单独记账。
- T3的早/晚256/512配对窗口与448平均容量，统一候选块、保护与不可恢复删除语义。
- 最大K-RMS方向作为`k_norm`，最小方向仅作validation诊断。
- T3 inputs/labels JSONL接入、自然QA alias scorer、统一结果导出、九checkpoint索引、验证集选择及逐更新原子恢复。
- 训练池256个context，九主配置候选8192 episode=32次遍历该池，不是8192个独立context。配置规模尚未冻结。

具体schema、规则差异和命令见[兼容契约](T2_T3_COMPATIBILITY.md)。旧t2-v1 checkpoint被新版loader拒绝，11月Colab结果保持独立。原完整ZIP未改动；本轮没有新增ZIP。

## 2. 真实执行环境与样本范围

本机Apple MPS，冻结Qwen3-1.7B/FP16，控制器FP32，PyTorch2.7.0、Transformers4.57.6。模型revision固定为`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。这不是本轮CUDA/Colab实跑结果。

每设置16个训练episode、batch8、2次更新、policy seed7917；从同一256题池按相同顺序取16题。验证为同一6题×2条ID schedule，在初始化与第2更新执行。三设置共48次训练执行，训练case只有16个独立context，验证case只有6个；没有三个训练seed。

先运行不带Code提示的版本，再按T3建议进行validation prompt诊断，最后在独立目录重新运行带Code提示的三设置。所有旧输出和源码快照保留，没有将prompt变化后的结果改名成旧实验。

## 3. 已解决的格式混淆

原prompt短训格式失败率：fixed 37.5%、episode_random 50%、shock 56.25%。

三道开发题中，full-cache有无`Code:`均为3/3正确；recent的格式失败从3/3降为0/3，严格EM从0/3变为1/3，而提取式EM仍为1/3。这表明修订改善的是格式合规，不能宣称检索能力提高。

更直接的核查：episode_random第一次更新之前的8条，两个prompt的prefix保留位置**8/8完全一致**，严格正奖励却从3/8变为6/8。这部分增益不能归功于RL。证据见[首批轨迹对照](../evidence/t2_t3_20261201/prompt_first_batch_comparison.json)。

选用的兼容候选prompt为`qwen3-nonthinking-prefix-v2-code-cue`。`Code:`属于assistant prompt，评分只看后续生成文本；严格scorer始终未改成数字提取器。此次选择只使用开发数据，正式final未打开。

## 4. 最终Code提示版本：三组验收均通过

| 设置 | 严格正奖励 | 格式失败 | 初始 / 训练后ID验证 | controller delta L2 | 完整性 |
|---|---:|---:|---:|---:|---|
| fixed | 6/16（37.50%） | 0/16 | 58.33% / 58.33% | 0.068094 | 通过 |
| episode_random | 10/16（62.50%） | 0/16 | 58.33% / 58.33% | 0.068252 | 通过 |
| shock | 9/16（56.25%） | 0/16 | 58.33% / 58.33% | 0.063151 | 通过 |

58.33%=7/12次执行，但仅6个独立验证case。三组曲线重合；未观察到短训验证提升。训练reward来自不同容量分布，不能据此排名训练设置。平均归一化动作熵约0.99996–0.99997，当前已观测状态下采样几乎均匀；参数改变不等于学到有效保留策略。

![最终兼容候选短训](../evidence/t2_t3_20261201/analysis_codecue/pilot_diagnostics.png)

三组均满足：梯度有限、控制器参数更新、真实LLM无梯度且权重hash不变、checkpoint重载logits一致、零query策略调用/淘汰、无删除复活。训练token加权平均容量均为448。

证据：[三checkpoint索引与审计](../evidence/t2_t3_20261201/pilot_checkpoint_index.json)、[完整分析JSON](../evidence/t2_t3_20261201/analysis_codecue/summary.json)。真实权重和逐episode日志在`results/t2v2_codecue_20261201/`；模型本体未重复打包。

## 5. 工程、学习与交接检查

- 62项原目录测试通过。隔离合并目录完整回归60通过、1跳过（该目录没有本机tokenizer缓存）；补入最终worked-schedule测试后，与自包含笔记本测试合计2项定向检查通过。跳过项已在原目录真实缓存上通过。
- 逐更新恢复测试在mock/CPU后端验证恢复后权重与不中断运行一致，未提交临时文件不计作完成，episode索引不重复。它不计作真实Qwen结果，也不宣称已做实际MPS断电恢复。
- 真实MPS工程gate通过：压缩与同状态mask的max JS约0.00013994，既定门槛0.001未放宽；argmax一致率1，未来扰动因果检查通过。
- T3 worked schedule被复现：early/late nominal budget均458752；query前占用分别512/384；post-append occupancy累计均5056，token加权值323584。这种query前占用差异是时点干预的一部分。
- 不带Code提示的三题行为诊断覆盖已训练/未训练、位置启发式、recent、K-norm双方向、random和full-cache，共45次执行；另存实际K-RMS候选分数spread图。它们是诊断数据，不属于最终Code提示版本的正式质量表，也不能把45次执行当45道题。
- 独立合并目录与真实gate的17个算法/依赖源码hash一致，已用真实模型执行T3格式外部validation输入，产出RL、recent、full-cache三条结果，并由独立导出步骤补齐T3统一schema。此处只有1个case，只证明交接链路。

![实际K分数spread诊断，原prompt](../evidence/t2_t3_20261201/analysis/key_rms_spread.png)

MPS的CUDA peak-memory字段为null；普通训练分项标记为host enqueue测时，诊断/外部输入采用同步分项测时。尚无正式T1 CUDA峰值显存与吞吐表。

## 6. 本地合并候选与继续训练

独立目录：`../r1-kv-retention-integration-20261201/`，分支`codex/t2-t3-prefix-v2`，以远程T3提交为base，加入T2工作树。原T2目录与实验原件保留。当前是本地合并候选，未推送为远程合并结果。

交接材料：

- [自包含Colab笔记本](../notebooks/T2_T3_PrefixV2.ipynb)：源码内嵌，不需源代码ZIP；主训练默认关闭，支持Drive实验目录恢复，最终只生成一个完整包供手动下载。新版笔记本已校验源码与语法，尚未在Colab运行。
- `configs/t2/t3_prefix_v2_codecue_fp16/`：三pilot及九main候选、evaluation contract与hash manifest。
- `scripts/t2v2_run.py`：prepare/gate/train/queue/diagnose/audit/evaluate-cases。
- `scripts/t2_t3_export.py`：补齐真实执行base commit、逐文件hash、checkpoint/case/config ID；不重新评分。自然任务需保留其真实QA prompt和独立scorer版本。

九主配置当前明确为[0/9](../evidence/t2_t3_20261201/main_checkpoint_index.json)，不能提前完成T2.4；可选容量变化特征训练消融T2.5暂缓。

按本轮Code提示版16条的均值，照搬8192×9候选约需91小时本机串行训练墙钟，尚未计验证、评估、模型加载与重试。这只是本机小样本外推，不能套作Colab耗时或正式系统成本表。因此合并主训练前仍需用目标环境实测冻结共同预算，保持三设置×三seed及配对时点，不按结果只给某组额外资源。

远程T3目前只有协议，尚缺自然任务生成、closed-book与final evaluator实现；未发现T1实现分支。后续合并训练还需接入这些实际输入与profiling，并冻结样本量、prompt/scorer、队列和final manifest。这里已经验证接口可以接入，不将缺失实现宣称完成。

本轮结论是：**T2兼容实现和真实短训链路可交接，格式混淆已显式处理；RL优势仍未建立。**
