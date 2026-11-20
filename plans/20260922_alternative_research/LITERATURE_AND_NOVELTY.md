# 文献依据、候选空白与查新边界

检索日期：2026-09-22。用途：内部选题和开发依据；不是系统综述或新颖性证明。来源优先原论文/官方论文库/出版商/作者原始技术资料，区分同行评审、预印本与工程文档。没有访问付费Web of Science/Scopus，不声称检索穷尽。OpenReview的一次直接打开遇到验证页，相关基础理论采用作者arXiv和作者页面核对。

## 1. 来源登记

| ID | 作品与可核查链接 | 类型/本次核查深度 | 支持什么、不能支持什么 |
|---|---|---|---|
| L01 | Chi等，2023， [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137) | 原论文arXiv条目、摘要 | 生成式动作与闭环背景；不证明本项目的自定义MuJoCo任务等同其PushT实验 |
| L02 | Agia等，CoRL 2024会议、PMLR 270 (2025):689–723，[Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress](https://proceedings.mlr.press/v270/agia25a.html) | 正式论文库、摘要与作者项目说明 | Sentinel已组合动作一致性和任务进展监测；A不能宣称首创这一组合 |
| L03 | Xu等，RSS 2025，[Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies](https://www.roboticsproceedings.org/rss21/p073.html)，DOI 10.15607/RSS.2025.XXI.073 | RSS正式条目、论文首页/摘要 | FAIL-Detect使用成功数据和conformal框架；“无需失败数据”已有人做 |
| L04 | Choi与Kim，2026-05-27，[Detecting Failures in Robot Manipulation via Distance-Aware Temporal Modelling](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ell2.70629) | Electronics Letters，DOI 10.1049/ell2.70629；方法部分核读 | 低维几何、时序和rollout校准已有直接近邻；A的几何特征不新 |
| L05 | Huang等，2026-06-07，[ActProbe: Action-Space Probe for Early Failure Detection of Generative Robot Policies](https://arxiv.org/abs/2606.08508) | 预印本；摘要及HTML相关段落 | 单次推理的动作chunk特征可用于低成本预警，也研究迁移/下游效用；不能把低成本、动作特征、跨策略迁移单独当A的新颖性 |
| L06 | Zhang等，2026-06-22，[Foresight: Failure Detection for Long-Horizon Robotic Manipulation with Action-Conditioned World Model Latents](https://arxiv.org/abs/2606.23085) | 预印本；摘要 | 终局标签与跨策略监测已有研究；不支持“没有逐帧标注就是创新” |
| L07 | Ma、Liu与Zhu，2026-09-03，[FailureSpot: Label-Efficient Timestamp-Level Failure Detection for Vision-Language-Action Models](https://arxiv.org/abs/2609.04277) | 预印本；HTML问题定义与标注/恢复段落核读 | 终局标签不能直接表示故障起点，少标签和恢复标注已有研究；A改为终局风险预测，明确不定位物理故障起点 |
| L08 | 2026-09-03，[FailBench: How Reliable are VLMs at Judging Robot Task Success?](https://arxiv.org/abs/2609.03611) | 预印本；标题/摘要核查 | VLM成功判断已有新基准；A采用仿真确定标签，不投入VLM评测方向 |
| L09 | Angelopoulos等，[Conformal Risk Control](https://arxiv.org/abs/2208.02814)，初稿2022，ICLR 2024；页面最新修订2025 | 原论文条目与作者资料 | 风险控制有既有理论，且需要具体假设；不是跨分布任意安全保证。A首版用更简单整轨分位阈值，不自称实现全部CRC |
| L10 | Angelopoulos与Bates，[A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511) | 作者教程/原论文条目 | 分位校准、有限样本与交换性基础；A的逐轨最大分数必须按整轨校准，不能从逐点误报率推导任意时刻保证 |
| L11 | Ng与Jordan，UAI 2000，[PEGASUS: A Policy Search Method for Large MDPs and POMDPs](https://ai.stanford.edu/~ang/papers/uai00-pegasus.pdf) | 作者原论文PDF，出处经大学书目核对 | 受控随机数用于策略比较已有长期历史；B不声称发明共同随机数 |
| L12 | Agarwal等，NeurIPS 2021，[Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264) | 原论文摘要及[作者项目页](https://agarwl.github.io/rliable/) | 少量run的不确定性与可靠评测；不能把其多任务汇总方法无条件套到单任务、两checkpoint上 |
| L13 | [PyTorch Reproducibility](https://docs.pytorch.org/docs/2.14/notes/randomness.html)；[Diffusers Reproducibility](https://huggingface.co/docs/diffusers/using-diffusers/reusing_seeds) | 官方工程文档 | 生成器有状态，seed不自动解决所有数值问题；在线版本不是本地版本，不能据此假设某个本地API存在 |
| L14 | Horace He/Thinking Machines Lab，2025-09-10，[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) | 作者原始技术文章，非机器人论文 | 批不变性与确定性有不同含义；B必须引用这类近邻，不能将LLM观察当机器人闭环既成事实 |

本表对论文的概括只覆盖已核对部分；没有逐篇完成补充材料、代码和全部实验表的复现。若执行Agent要主张“对某方法有提升”，必须进一步读该方法全文和代码，完成输入匹配的公平比较。

## 2. 检索轨迹（可重做）

使用通用网页检索定位原始来源，必要时限定arxiv.org、proceedings.mlr.press、openreview.net；检索结果中的论坛、聚合站和专利聚合页不作为本计划科学依据。

主要查询包括：

- `robot imitation learning action chunking temporal ensembling execution horizon evaluation 2025 2026 failure prediction`
- `robot policy failure detection STAC sentinel temporal consistency conformal prediction 2025 2026`
- `robot learning failure prediction progress conformal early stopping manipulation 2026`
- `robot failure detection calibration policy transfer scarce successes`
- `robot failure detection few calibration 2026`
- `diffusion policy evaluation batch size random seed reproducibility robot policy stochastic inference`
- `diffusion policy batch reproducibility`
- `diffusion policy batch-invariant`
- `robot evaluation random number batch`
- `robot evaluation common random numbers`
- `PEGASUS Ng Jordan 2000`
- `Conformal Risk Control Angelopoulos Bates Fisch Lei Schuster`

查询没有命中某一精确组合，只能作为继续查新的线索，不是“不存在该研究”的证据。2026-09之后的成果当然未覆盖；正式投稿前必须更新。

## 3. 创新性对照与终止门

| 候选主张 | 现有工作重合 | 可以研究的剩余问题 | 足以否定新颖性的证据 |
|---|---|---|---|
| A：低成本几何/动作失败预测 | L02–L07已大量覆盖 | 不作主要创新，仅作为可复算测量工具 | 无需再查即可排除“首次” |
| A：成功稀缺、配方/模式迁移与迟到成功的风险—成本审计 | L03/L04校准、L05迁移和效用、L07恢复均有局部重合 | 固定数据和模型资产下，成功校准量不足是否让安全误停目标不可判定；固定批推理是否吞掉节省收益 | 近邻已经用同类成功稀缺曲线、终局成功保留、跨配方/模式与批成本审计回答同一问题，则降级复现 |
| B：每episode生成器、共同噪声 | L11/L13已知 | 不作单独方法贡献 | 无需再查即可排除“首次” |
| B：机器人闭环中分离噪声分配与数值批依赖，并测量比较结论与成本 | L14覆盖LLM数值问题，L12覆盖评估统计 | 同一噪声、不同slot；同一噪声、不同batch；闭环终局与统计单位是否受到影响 | 已有机器人论文完整完成此分离与下游比较，则改为复现或明确增加有价值的新问题，不硬凑差别 |

创新置信判断：A风险较高，B中等；这只是基于当前检索的主观规划判断，不是录用概率或查新机构认证。两个课题均需内容贡献；单环境、少模型本身不会因为protocol严谨就自动成为顶会论文。

## 4. 开发前的有界全文复核任务

执行Agent用不超过一个工作日完成 `RELATED_WORK_CHECK.md`，至少检查L02–L07与L11–L14的正文/附录中是否已有上述组合；逐项记录确切章节/表格或明确“未能访问”。不得只凭标题或摘要宣告原创。阅读任务可以与CPU输入审计按顺序交替推进，无需停止所有开发等待用户。

输出五列：closest_work、same_question、same_inputs、same_estimand、remaining_difference。若仅区别是模型品牌、环境名称或“更便宜”，判定新颖性不足；保留工程实现选择，但停止将其作为新方法定位。若用户只要求开发工具而非论文，此结论不阻断已授权工程工作；本项目当前需求是科研后备路线，应明确告知研究价值变化。

不要求执行Agent追加大型新任务来“补创新”。需要第二任务、更多checkpoint或额外GPU预算时，先交付首轮证据与新协议，再由用户决定。
