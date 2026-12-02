# 用 Google Colab 运行 T2

可以用Colab，不要求自行租服务器。Colab是运行平台，NVIDIA是GPU厂商；Colab分配的GPU也可能是NVIDIA。先使用免费GPU完成M2，再根据实测耗时和额度决定主实验方案。

## 开始

1. 打开 [Google Colab](https://colab.research.google.com/)，选择“上传笔记本”，上传随附的 `T2_M2_Colab.ipynb`。
2. 在“运行时 → 更改运行时类型”选择GPU，连接运行时。只有CPU时先不要启动Qwen实验。
3. 依次执行笔记本。在代码上传单元格选择随附的 `T2_colab_source_20261115.zip`。这是本次修改后的完整执行代码；直接clone旧GitHub main不会包含新增的T2实现。
4. 笔记本自动选择精度，依次执行preflight、工程gate、三设置M2训练和validation对照。任何gate失败都会停止；保存错误日志，不修改阈值强行继续。
5. 会话结束前运行最后一格下载结果ZIP；也可在开始前自行开启可选Drive保存。主实验不会自动启动。

## 重复运行与断线恢复（2026-11-15修复）

- 上传单元格每次创建新的工作目录，核对源包文件hash；重复上传不会覆盖旧代码或结果。
- 初始化输出单元格每次启动新的实验目录，并保存`/content/t2_active_run.json`。**已有训练结果时不要为了恢复变量重跑初始化**，直接执行评估或下载单元格；这两格会从磁盘恢复上下文。
- 训练和评估单元格会核验并复用已完成输出；目录存在但未完成时明确停止，不覆盖、不静默排除。
- 每组训练和每组评估完成后都会生成阶段ZIP并请求浏览器下载。请确认下载真正完成，`/content`里的ZIP本身仍是临时文件。
- 若浏览器下载组件提示JavaScript/访问错误，已完成的实验文件仍可存在；可从左侧Files找到ZIP，右键选择Download。最终下载单元格只生成完整包并给出手动下载提示；完整包校验后，只保留这一份即可，不必保留所有阶段包。
- 若出现`NameError: REGIMES/RUN_TAG is not defined`，通常是当前内存变量不在；修复版可从active-run文件恢复。若磁盘文件也不在，页面上旧输出不能恢复checkpoint，需要从已下载ZIP/Drive恢复，或重新训练。
- 若手工指定实验目录，应先核对其中的`config.json`、`manifest.json`、`best.pt`、`final.pt`和审计结果；不能把新的空目录当成先前已完成运行。

## 精度与资源

- T4采用FP16冻结LLM，控制器FP32；具备原生BF16的GPU使用BF16。每种精度分别生成配置、重跑gate、保存版本，主比较不混合精度或GPU型号。
- 使用项目锁定Qwen3-1.7B revision及Transformers4.57.6。Colab预装PyTorch要求至少2.6，记录实际版本；版本与原型不同时，以新gate证据重新验收。
- [NVIDIA T4资料](https://www.nvidia.com/en-us/data-center/tesla-t4/)说明其FP16能力；[Ampere架构指南](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)说明原生BF16支持。
- [Colab官方资源说明](https://research.google.com/colaboratory/faq.html)明确GPU型号、额度和会话时长不保证。免费额度是否覆盖全部九主运行，需要真实pilot后测算，当前没有给出保证。
- 一个job中途断开时，当前runner不支持从中间update续训；已有完整job的checkpoint和manifest可保存复用。不要覆盖失败目录或把缺失结果当0分。

## 这份笔记本执行什么

三训练设置各96条episode、12个更新，policy seed7917，共288条训练；每次选择checkpoint只访问validation。三策略和baseline/full-cache在32条相同validation、4个schedule上比较，baseline只跑一次，共896条评估episode。训练内checkpoint validation另计。

这不包含正式九运行、独立test统计、自然QA adapter和T1系统成本测量。M2项目整体验收还需这些对应交接项；详细边界见 [M1/M2执行方案](T2_M1_M2_PLAN.md)。

当前交付的是可执行Colab材料；尚未在用户的Colab GPU会话中完成运行。实际已执行的CPU和本机真实Qwen实验见 [执行报告](T2_EXECUTION_REPORT.md)。
