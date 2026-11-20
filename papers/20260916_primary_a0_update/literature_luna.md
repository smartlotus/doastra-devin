# 机器人模仿学习空间泛化：原始文献核验备忘录（Luna，2026-09-13）

## 核验范围与证据边界

本备忘录仅依据联网检索到的原始论文页面、PMLR 页面或作者项目页整理。已核验的本项目结果仅限用户给出的摘要数字：局部确认 target+x20 mm：A0=22、A2=29、DP=70（每组 n=100）；joint+x20：A0=13、A2=35、DP=63（每组 n=100）；学生侧只有一个完整 seed 的三组 N=20 初步对照。这里的“确认”不等于独立复现实验。标准二维 PushT 基准与本项目 MuJoCo SO100 机械臂 PushT 不应直接等同。

## 原始文献核验表

| 文献 | 标题、作者、年份 | 原始链接 | 可支持的具体论点 | 不能据此推出 |
|---|---|---|---|---|
| ACT | *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn, 2023；论文提出 Action Chunking with Transformers | https://arxiv.org/abs/2304.13705；作者项目页 https://tonyzhaozh.github.io/aloha/ | ACT 学习动作序列生成模型；作者报告在真实双臂精细操作任务中用约 10 分钟示范达到若干任务 80–90% 成功，并强调 action chunking 可缓解逐步误差累积。 | 论文摘要未证明 ACT 对任意空间平移具有等变性或零样本鲁棒性；不能把其结果直接当作本项目 SO100/MuJoCo 平移实验的先验结论。 |
| Diffusion Policy | *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, Shuran Song, 2023；IJRR 版本作者页 | https://arxiv.org/abs/2303.04137；https://diffusion-policy.cs.columbia.edu/diffusion_policy_ijrr.pdf | 条件去噪扩散策略；结合视觉条件、时间序列扩散 Transformer 与 receding-horizon control；在多个机器人操作基准上报告平均性能提升。它说明 DP 是强的序列生成基线，并非空间变换保证。 | 不能从论文的总体基准平均值推断对 x/y 目标平移的因果鲁棒性，也不能把标准 PushT 与 SO100 任务/观测/动力学直接类比。 |
| DAgger | *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, Stephane Ross, Geoffrey Gordon, Drew Bagnell, 2011, AISTATS/PMLR 15:627–635 | https://proceedings.mlr.press/v15/ross11a.html；PDF https://proceedings.mlr.press/v15/ross11a/ross11a.pdf | 说明行为克隆的 i.i.d. 假设在序列决策中失效：策略动作改变后续观测分布；DAgger 通过在学习策略诱导的状态上请求专家标签并聚合数据，针对该分布偏移给出 no-regret 分析。 | 本项目若仅离线使用仿真专家轨迹，不能声称实现 DAgger 或解决部署时分布偏移；DAgger 还需要交互 rollout 与专家纠正标签。 |
| 空间泛化 | *Spatial Generalization of Visual Imitation Learning with Position-Invariant Regularization*, Zhao-Heng Yin, Yang Gao, Qifeng Chen, 2023（OpenReview 版本） | https://openreview.net/pdf?id=N00uQFLlvHC | 将“空间泛化”定义为测试时出现训练未见的实体位置配置；指出视觉模仿策略可能过拟合绝对坐标而忽略对象间关系，并提出位置不变正则化以保留关系信息、削弱绝对位置信息。 | 这是视觉模仿学习基准和方法论文，不能直接证明 ACT/DP 在 MuJoCo SO100 上的表现；也不能把其方法效果当作本项目方法已实现。 |
| HAN | *Generalization Through Hand-Eye Coordination: An Action Space for Learning Spatially-Invariant Visuomotor Control*, Chen Wang, Rui Wang, Ajay Mandlekar, Li Fei-Fei, Silvio Savarese, Danfei Xu, 2021 | https://arxiv.org/abs/2103.00375；项目页 https://sites.google.com/stanford.edu/han | 提出 Hand-eye Action Networks，通过面向目标的动作空间编码手眼协调；作者报告在多阶段操作任务的新场景配置上实现零样本空间泛化。可作为“显式空间不变/关系化动作表示”方向的直接先例。 | 该结果不等于普通 ACT 或 DP 自带空间不变性，也不等于对本项目目标平移协议的验证。 |
| 数据覆盖/组合泛化 | *Efficient Data Collection for Robotic Manipulation via Compositional Generalization*, Jensen Gao, Annie Xie, Ted Xiao, Chelsea Finn, Dorsa Sadigh, RSS 2024 | 项目页 https://iliad.stanford.edu/robot-data-comp/；RSS PDF https://www.roboticsproceedings.org/rss20/p013.pdf | 研究示范数据中环境因素的组合泛化与采样策略；报告覆盖有意义的因素组合、利用先验机器人数据会影响真实机器人泛化，并提出按组合结构改善数据收集效率。支持“示范空间覆盖与组合结构影响泛化”的谨慎论点。 | 其环境因素与数据收集协议不同于本项目的 ±20 mm 目标/关节平移；不能直接换算本项目所需示范数量或性能。 |

## 面向本项目的谨慎相关工作段落（可直接插入）

已有工作分别从序列建模、空间表示与数据收集角度讨论机器人模仿学习的泛化。ACT 将动作 chunking 与 Transformer 结合，用动作序列生成降低逐步预测误差累积；Diffusion Policy 将动作序列建模为条件扩散过程，并结合 receding-horizon control，因而适合作为强的序列策略基线（Zhao et al., 2023；Chi et al., 2023）。这些论文的主要实验并未给出对任意平移变换的等变性保证，因此不能仅由算法名称推断空间鲁棒性。空间泛化研究指出，视觉模仿策略可能依赖物体的绝对位置而未充分编码物体间关系，并探索位置不变正则化；Hand-eye Action Networks 则通过目标相关动作空间追求对新场景配置的空间不变控制（Yin et al., 2023；Wang et al., 2021）。此外，示范数据的因素覆盖和组合结构会影响未见配置上的泛化，数据收集策略因此是独立于策略网络的重要变量（Gao et al., 2024）。从序列决策角度，DAgger 说明仅在专家分布上做离线监督学习会遭遇由自身动作诱导的观测分布偏移，缓解它需要在学习策略访问的状态上获得专家纠正标签（Ross et al., 2011）。因此，本项目在 MuJoCo SO100 机械臂 PushT 中报告 target 与 joint 平移测试时，应将结果表述为特定任务、特定平移幅度和有限示范协议下的经验比较；它们不能直接外推为标准二维 PushT 的结论，也不能据此声称提出了普适的空间等变方法。

## 与当前结果相容的解释与措辞

在用户提供的局部确认结果中，DP 在 target+x20 mm（70/100）与 joint+x20（63/100）高于 A0（22/100、13/100）和 A2（29/100、35/100）。这可以报告为“在本协议和该样本量下，DP 显示更高的平移测试成功率”；不能写成“DP 已证明具有空间平移不变性”。A2 相比 A0 的差异也只能作为当前实验条件下的观察，不能在没有更多 seeds、置信区间或统计检验时写成稳定优势。

关于有限示范，建议写“示范轨迹对工作空间/目标位置的覆盖是可检验的实验变量；未覆盖的平移可能导致观测和动作分布外推”。不要把每组 n=100 的评测回合误写成示范数量；也不要把学生侧单个完整 seed、三组 N=20 的初步对照写成充分的统计证据。关于仿真专家，建议写“仿真专家轨迹与学生部署分布之间可能存在动力学、视觉、控制频率或状态访问差异；离线行为克隆无法自动消除该分布偏移”。除非实际加入交互式专家纠正、域随机化/适配或其他已实施机制，不应声称已解决 sim-to-real 或 DAgger 意义下的偏移。

## 标准引文（BibTeX）

```bibtex
@article{zhao2023learning,
  title={Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware},
  author={Zhao, Tony Z. and Kumar, Vikash and Levine, Sergey and Finn, Chelsea},
  journal={arXiv preprint arXiv:2304.13705}, year={2023},
  url={https://arxiv.org/abs/2304.13705}
}
@article{chi2023diffusion,
  title={Diffusion Policy: Visuomotor Policy Learning via Action Diffusion},
  author={Chi, Cheng and Xu, Zhenjia and Feng, Siyuan and Cousineau, Eric and Du, Yilun and Burchfiel, Benjamin and Tedrake, Russ and Song, Shuran},
  journal={arXiv preprint arXiv:2303.04137}, year={2023},
  url={https://arxiv.org/abs/2303.04137}
}
@inproceedings{ross2011reduction,
  title={A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning},
  author={Ross, Stephane and Gordon, Geoffrey and Bagnell, Drew},
  booktitle={Proceedings of AISTATS}, volume={15}, pages={627--635}, year={2011},
  url={https://proceedings.mlr.press/v15/ross11a.html}
}
@article{yin2023spatial,
  title={Spatial Generalization of Visual Imitation Learning with Position-Invariant Regularization},
  author={Yin, Zhao-Heng and Gao, Yang and Chen, Qifeng}, year={2023},
  url={https://openreview.net/pdf?id=N00uQFLlvHC}
}
@article{wang2021generalization,
  title={Generalization Through Hand-Eye Coordination: An Action Space for Learning Spatially-Invariant Visuomotor Control},
  author={Wang, Chen and Wang, Rui and Mandlekar, Ajay and Fei-Fei, Li and Savarese, Silvio and Xu, Danfei},
  journal={arXiv preprint arXiv:2103.00375}, year={2021},
  url={https://arxiv.org/abs/2103.00375}
}
@inproceedings{gao2024efficient,
  title={Efficient Data Collection for Robotic Manipulation via Compositional Generalization},
  author={Gao, Jensen and Xie, Annie and Xiao, Ted and Finn, Chelsea and Sadigh, Dorsa},
  booktitle={Robotics: Science and Systems}, year={2024},
  url={https://www.roboticsproceedings.org/rss20/p013.pdf}
}
```

## 联网记录

本次联网检索成功返回上述原始来源的标题、作者、年份、摘要或元数据。未使用证书绕过、未下载或读取本地 doastra/其他目录数据。此前主代理报告的 PowerShell `Invoke-WebRequest` SSL 失败不影响本次 web 工具返回；若后续需要逐页 PDF 文本核对，应记录任何新的 TLS/网络失败，不以搜索摘要替代未核验的细节。

## 第二轮原始首页/官方元数据复核（2026-09-13）

- ACT：arXiv 官方页面明确显示标题、作者顺序 Tony Z. Zhao、Vikash Kumar、Sergey Levine、Chelsea Finn，提交日期 2023-04-23；摘要明确写出 ACT、动作序列生成模型和 80–90%/10 分钟等表述。页面：https://arxiv.org/abs/2304.13705。
- Diffusion Policy：arXiv 官方页面明确显示标题、作者顺序 Cheng Chi、Zhenjia Xu、Siyuan Feng、Eric Cousineau、Yilun Du、Benjamin Burchfiel、Russ Tedrake、Shuran Song，首次提交 2023-03-07；摘要明确写出 12 tasks/4 benchmarks、46.9% 平均提升、receding horizon 等。页面：https://arxiv.org/abs/2303.04137。
- HAN：arXiv 官方页面明确显示标题、作者顺序 Chen Wang、Rui Wang、Ajay Mandlekar、Li Fei-Fei、Silvio Savarese、Danfei Xu，首次提交 2021-02-28；摘要明确写出训练数据未覆盖的新场景配置与 zero-shot spatial generalization。页面：https://arxiv.org/abs/2103.00375。
- Gao et al.：作者项目官方页逐行列出 Jensen Gao、Annie Xie、Ted Xiao、Chelsea Finn、Dorsa Sadigh，并标注 RSS 2024；页面同时给出摘要与引用 BibTeX，明确项目研究组合泛化、数据收集策略和 77.5%/2.5% 迁移对照。页面：https://iliad.stanford.edu/robot-data-comp/。RSS PDF 请求因响应体过大（26,773,836 bytes）被联网工具拒绝，因此没有把 PDF 全文称为已读；作者顺序/年份由作者官方页核验。
- Yin et al.：OpenReview PDF 的可检索首页文字明确显示标题 *Spatial Generalization of Visual Imitation Learning with Position-Invariant Regularization* 与作者 Zhao-Heng Yin、Yang Gao、Qifeng Chen；首页摘要和引言明确给出空间泛化定义、绝对/关系信息区分及 POINT 正则化。OpenReview 网页重定向到验证页，无法取得结构化官方年份字段；RSS 2023 Workshop 的引用记录可支持“2023 workshop 版本”的谨慎写法，但应在论文中标明其为 workshop/preprint，不能写成已核验的期刊发表年份。链接：https://openreview.net/pdf?id=N00uQFLlvHC。

## 补充：仿真物理引擎与统计原始文献（仅在确有需要时引用）

| 文献 | 标准书目信息 | 原始/权威链接与核验状态 |
|---|---|---|
| MuJoCo | Emanuel Todorov, Tom Erez, Yuval Tassa. “MuJoCo: A physics engine for model-based control.” *2012 IEEE/RSJ International Conference on Intelligent Robots and Systems*, pp. 5026–5033, 2012. DOI: 10.1109/IROS.2012.6386109. | 作者/论文 PDF 首页可核验：https://homes.cs.washington.edu/~todorov/papers/TodorovIROS12.pdf；MuJoCo 官方 GitHub 也提供同一 BibTeX：https://github.com/google-deepmind/mujoco。 |
| Wilson | Edwin B. Wilson. “Probable Inference, the Law of Succession, and Statistical Inference.” *Journal of the American Statistical Association*, 22(158):209–212, 1927. DOI（Taylor & Francis 元数据）：10.1080/01621459.1927.10502953；JSTOR stable record：10.2307/2276774。 | 论文扫描首页显示题名与作者 Edwin B. Wilson：https://jhanley.biostat.mcgill.ca/c607/ch08/wilson_jasa_1927.pdf；书目信息与 DOI：https://cir.nii.ac.jp/crid/1361137045254862848。 |
| Holm | Sture Holm. “A Simple Sequentially Rejective Multiple Test Procedure.” *Scandinavian Journal of Statistics*, 6:65–70, 1979. DOI: 10.2307/4615733. | 论文 PDF 首页显示作者 STURE HOLM、题名、期刊卷页年份：https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf；Crossref/CiNii DOI 元数据：https://cir.nii.ac.jp/crid/1370022307169783306。 |

Wilson 与 Holm 仅在论文确实报告比例区间或多重比较校正时才建议加入正文引用；它们不是 ACT/DP 空间泛化的直接先例。上述 MuJoCo 引用用于说明仿真器来源，不足以证明仿真专家到学生部署的分布偏移大小。
