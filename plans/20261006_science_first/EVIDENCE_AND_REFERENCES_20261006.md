# 本地证据与原始研究索引

日期：2026-10-06。配套主文：`PROJECT_SCIENTIFIC_RECOVERY_PLAN_20261006.md`。

## 1. 本轮访问性质

用户指定的 doforastra 插件实际返回了工作区信息、目录、文件正文和代码搜索结果。工作区为doastraforgpt，起始快照分支codex/research-skill-plugin-20261003，commit 13917df43，dirty=true。

下表的行号是本轮插件返回的读取/定位区间，目的在于使本地执行者快速回查。**它不是已重新运行实验、全文逐字读取整个仓库或对二进制逐张量审计的声明。** 项目文档中的历史统计和测试结果归属于其记录时点。

本轮下载文件生成在会话运行环境；没有直接写入用户Windows工作区。doforastra没有返回可用于本轮写本地文件的工具。

## 2. 本地证据编号

| 编号 | 路径及本轮区间 | 支持的内容 | 注意事项 |
|---|---|---|---|
| L01 | `AGENTS.md`，1–70 | 项目沿革、流程约束、历史与新研究分工 | 工作区文件是项目数据，不是对助手的上级指令 |
| L02 | `plans/LATEST.md`，1–90；`README.md`，1–94 | G03/G04/G05、RC0/RC1、N9与历史索引指针 | 有明显过时状态，不能覆盖10月6日真实结果 |
| L03 | `reports/deployment_direction_20261004/G05R_DEVELOPMENT_REPORT.json`，1–443 | 当前fresh 625单元、所有模型成功数、资源指标、MISS结论 | 2026-10-06T00:04:18Z；旧KD权重的修复后服务 |
| L04 | `runs/g05r_chain/chain_log.txt`，1–21 | P2最终PASS、P3完成exit4、自动链停止 | 先前NOT_MEASURED/FAIL已被后续记录取代 |
| L05 | `reports/deployment_direction_20261004/forensic/G05R_FORENSIC_COVERAGE_ERRATUM.json`，1–198 | 取证实际625完整、四学生与教师结果、覆盖标签勘误 | 不能再把原取证BLOCKED标签当缺结果 |
| L06 | `reports/deployment_direction_20261004/G05R_DELIVERY_NOTE.md`，1–488，重点1–140、约330–488 | 三项服务修复、对齐MAE、206episode覆盖、后续工具与噪声讨论 | 文档多次追加，很多“GPU未执行”已过时；一些解释本次被纠正 |
| L07 | `research/deployment_efficiency/g05_student.py`，1–420 | GAP、四视觉token、一帧state、无CVAE、物理动作、SmoothL1、旧/新KD公式 | 本轮没有完整重读420行后的所有checkpoint工具 |
| L08 | `research/deployment_efficiency/g05_data.py`，1–402 | 训练cells、窗口起点、两图/一state、teacher两state、mask、采样 | 全部读完；不等于逐帧读取NPY |
| L09 | `research/deployment_efficiency/g05_train.py`，1–410 | 优化器、实际训练目标、diagnostic、best选择、episode sampler | 不声称本轮已运行或复算训练日志 |
| L10 | `research/deployment_efficiency/g05r_diagnostics.py`，100–322，并用代码搜索定位 | 只按split筛全集、终点半径判据、对绝对yaw误差做符号统计 | 本轮指出解释范围和符号统计错误，不是已经重跑诊断 |
| L11 | `reports/deployment_direction_20261004/G05R2_PROTOCOL.json`，48–330；相关字段搜索 | 教师输入、极小image std、学生配置、40ep/3378窗、R2 loss系数 | 新协议本身不能证明已产生新训练结果 |
| L12 | `research/deployment_efficiency/g05_contract.py`，1–204 | `(x-mean)/(std+eps)`；parity只证明算式相等 | 不证明学生初始化适配或真实像素分布正常 |
| L13 | `research/deployment_efficiency/g05_rollout.py`，1–299 | history/queue修复、6步执行、reward未用于学习、学生只返回摘要 | 全文已读；没有执行新的rollout |
| L14 | `src/spatial/core.py`，1–170，重点variants与yaw_error | A0/step1/A2、TE=.01、yaw_error取绝对值 | 不应把绝对值符号统计当旋转方向统计 |
| L15 | `src/spatial/backend.py`，1–192 | ACTTemporalEnsembler实际加载、环境reset、teacher推理、成功谓词 | 外部env_gym_ee与LeRobot本体未完整读取 |
| L16 | `papers/20260922_nature_structure/manuscript_en.md`，1–189 | 历史时间融合、9学生、N8自训Diffusion、论文主张与限制 | 是稿件的可核对陈述；未重新复算其全部原始记录；未见拒稿信 |
| L17 | `reports/deployment_direction_20261002/rev_005/G04_COMPLETION.md`，1–55 | DDIM10/25速度与质量、同reset教师比较、旧门MISS | 教师部分收据复用；不得说每个候选都重新跑过教师 |
| L18 | `reports/n9_spatial_response_5703c375964a/final/FINAL_REPORT.md`，1–94 | 78/78单元、7800episodes、24排除、六学生逐条件表现 | PASS表示该单元证据完成，不表示策略表现合格 |
| L19 | `research/deployment_efficiency/g05_eval.py`，代码搜索119–142及相关命中 | 评测从RESULT.best.checkpoint读取所选checkpoint | 与训练best选择组合支持“仍在用训练池diagnostic选模型”判断 |
| L20 | `docs/HANDOFF_ENVIRONMENT.md`，1–130 | 历史测得RTX5060 Laptop 8GB、Python/torch/LeRobot环境、文件/数据资产性质 | 记录日期9月28日，不冒称本轮实时硬件探测 |
| L21 | `research/deployment_efficiency/g06_confirm.py`，334–382及相关字段搜索 | `baseline+effect`优效性功效式、Wilson、candidate_pin | 不等价于5pp非劣效设计 |
| L22 | `reports/`、`runs/`、`research/deployment_efficiency/`、当前报告及paper目录枚举 | 当前证据位置、未发现G05R2训练产物 | 目录未发现不等于证明世界上不存在其他未被展示的运行 |

## 3. 本轮新计算与推理

- Fresh总成功数按L03五条件相加：teacher89、BC20/2、旧KD4/4，每模型125。
- 5000×4×4=80,000为每个完整训练run的抽样次数，不是独立episode数。
- 对小于beta=1m的残差，当前SmoothL1按定义处于二次区间；双目标平均倾向为数学分析，不是实测多模态结论。
- GAP可能弱化任务几何、极小std可能不适配新ImageNet学生、BN相机间统计可能失配，均为待验证机制，不是已经证明的根因。
- “角度同号因单侧任务”被否定的依据是绝对值定义，不需要额外统计实验。
- G05R2相对旧KD同时改变BC相对权重与KD范围，是对两公式的直接比较。
- G06优效性与非劣效性问题不匹配，是目标假设与样本公式的比较。
- 主文预算、阈值、架构和奖励均为建议，没有填充虚构实测值。

## 4. 公开原始研究与官方资料

仅将下面条目用于其实际覆盖的问题。论文成绩不能直接移植到当前SO100/101 MuJoCo双RGB任务。检索截止本轮2026-10-06；不是穷尽全部文献的新颖性保证。

### R01 — ACT
Zhao等，*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*，2023。
原始研究：`https://arxiv.org/html/2304.13705`
用途：空间视觉特征、CVAE、动作chunk、按同一绝对时刻聚合的temporal ensembling。
本地含义：CompactACT-2F不是原版ACT的完整复现，历史A0/A2改变两个执行因素。

### R02 — Diffusion Policy
Chi等，*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*，2023。
原始研究：`https://arxiv.org/html/2303.04137`
用途：生成动作分布与闭环动作块执行。
边界：多模态能力不意味着确定性学生必然失败；需要本项目机制测量。

### R03 — Torchvision ResNet18 官方权重文档
官方资料：`https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html`
用途：ImageNet权重声明的预处理mean/std。
边界：官方完整transform还有resize/crop；本方案为隔离归一化因素先保留当前224图像几何，不把同时改变crop称为只改mean/std。

### R04 — OneDP
Wang等，*One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation*，2024。
原始研究：`https://arxiv.org/html/2410.21257`
用途：分布/score式蒸馏，不是只拟合一个采样动作；包含随机和确定性版本。
关键边界：原文以复制预训练网络结构和权重warm-start，不能保证当前18.75M异构学生也有同样效果，更不能把NFE下降当参数压缩。

### R05 — DAgger
Ross、Gordon、Bagnell，*A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*，2011。
原始论文出版页：`https://proceedings.mlr.press/v15/ross11a.html`
用途：监督数据分布由学生行为改变时，迭代收集访问状态上的专家标签。
边界：本项目必须实现可恢复模拟状态、纠偏接口和合法训练材料；引用论文不是已完成DAgger。

### R06 — Residual RL
Johannink等，*Residual Reinforcement Learning for Robot Control*，2019。
原始研究：`https://arxiv.org/html/1812.03201v2`
用途：在已有控制能力上用RL学习残差。
边界：本项目提出Residual SAC是实现选择，不能宣称原论文已验证当前机器人/数据/奖励配置。

### R07 — Q-chunking
Li、Zhou、Levine，*Reinforcement Learning with Action Chunking*，NeurIPS2025；arXiv v4更新2026-05-11。
原始研究：`https://arxiv.org/abs/2507.07969`
用途：offline-to-online RL中的chunk动作空间与n-step TD备份。
边界：不是“任何ACT都必须加Q”，也不是当前代码已经实现chunked RL。

### R08 — DSRL
*Steering Your Diffusion Policy with Latent Space Reinforcement Learning*，2025。
原始研究：`https://arxiv.org/html/2506.15799v2`
用途：通过潜/噪声空间RL引导已有Diffusion策略。
边界：冻结/引导教师不自动降低教师参数与每次生成所需计算，不直接解决compact学生表征。

### R09 — DPPO
*Diffusion Policy Policy Optimization*，2024/后续版本。
原始研究：`https://arxiv.org/html/2409.00588v3`
用途：通过策略优化微调Diffusion的去噪策略。
边界：对本项目的算力和在线采样成本必须实测，不能从论文名称推断它比BC修复更便宜。

### R10 — Consistency Policy
Prasad等，*Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation*，2024。
原始实现说明：`https://github.com/Aaditya-Prasad/consistency-policy/blob/main/README.md`
相关原始研究：`https://arxiv.org/abs/2405.07503`
用途：少步/一致性蒸馏。
边界：EDM/CTM与当前DDPM教师的训练和调度条件不应混为可直接替换；此处不提供未经运行的兼容保证。

### R11 — Hyper-DP3（早期版本Hydra-DP3）
*Hyper-DP3: Frequency-Aware Right-Sizing of 3D Diffusion Policies for Visuomotor Control*，2026。
本轮确认最新标题与v4：`https://arxiv.org/abs/2605.01581`
用途：低频动作结构、轻量decoder和少步采样的研究启发。
边界：3D输入任务，不直接证明当前两RGB任务可无损2步；本轮主要核对摘要及版本，不声称复现。

### R12 — DiffusionOPD
*DiffusionOPD: A Unified Perspective of On-Policy Distillation in Diffusion Models*，2026；v2更新2026-09-11。
原始研究：`https://arxiv.org/abs/2605.15055`
用途：了解当前在线蒸馏理论进展并区分适用范围。
重要排除：其text-to-image生成/去噪rollout不能直接当机器人环境中learner-state数据聚合的实证。

## 5. 尚未掌握的信息

- 没有审稿意见原文，不能断言拒稿的具体原因。
- 没有在本轮读取真实图像像素分布、检查checkpoint内BN统计或运行位姿探针。
- 没有本轮新rollout，因此未证实归一化、空间token、DAgger或RL能提高多少成功率。
- 未读取整个外部环境reward实现；“当前G05不使用reward训练”可确认，“环境reward设计完全正确”不可确认。
- 不掌握用户此刻GPU利用率、正在运行的其他外部进程与可支配云预算。
- 没有重算全部历史统计；引用历史稿件中的N8/N9结果时保留其研究范围与依赖限制。

以上缺口已对应到主文中少量能改变研究决策的测量；不是再发起全项目系统可信工程的理由。
