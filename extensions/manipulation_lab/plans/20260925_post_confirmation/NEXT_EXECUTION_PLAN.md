# CubePlace 支线执行计划：独立确认阴性后的稳定性与闭环失效诊断

版本：2026-09-25 / v1。范围：manipulation_lab，L1独立CubePlace任务。
状态：**计划交付；下一执行阶段从P0开始，不自动发车。**

## 0. 执行 Agent 首屏指令

1. 不再执行旧预算微预演、旧500步采样对照或“M1尚未采集”的历史计划；这些阶段已有后续结果。
2. 当前锚点是 `reports/m1_transport_20260925/experiment_006/`：C7两项预注册终点均只有1/3种子通过，低于2/3；home为0/12。独立确认失败，学生尚未完成任务。
3. **先做已有数据的证据对账、训练过程诊断和闭环事件诊断，不立即加训练步数、加种子、换LR或调整成功门。**
4. 保留已打开的确认test与home窗口作为历史确认材料；不得用它们选择下一干预、选checkpoint、调阈值后再冒充独立确认。
5. 当前请求只授权更新计划。以后收到“执行本计划”的开发指令，先完成P0–P3的工具与离线工作；模型推理/资源使用遵守当前授权及支线资源门。新的优化训练、采集、rollout需要具体的新规格和启动授权。
6. 只在 `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab` 内开发；不读写doastra，不检查/控制N9，不改全局环境或只读lerobot。默认单Agent，GPU/渲染串行。

本文件是新的近期执行入口；[CubePlace长期路线](../20260924_cubeplace_first_class/RESEARCH_PROGRAM.md)继续规定独立任务定位，但其中早于experiment_006的“下一步”不再直接执行。S1论文状态保持完成，CubePlace结果独立记录。

## 1. 路径、输入与当前状态

命令工作目录：`C:/Users/28389/Desktop/doastraforgpt`（PROJECT）。
模块根：`C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab`（下文LAB）。
文档中的LAB只是路径缩写，不是环境变量。模块CLI的run/dataset路径相对LAB，PowerShell文件路径相对PROJECT。

最小读取顺序：

1. 根AGENTS、`docs/AGENT_WORKFLOW.md`、`docs/RESEARCH_TRACKS.md`。
2. LAB的 `reports/m1_transport_20260925/experiment_006/PREREGISTRATION.md`、`RESULT.md`。
3. 同级experiment_004/005的RESULT和预注册；`analysis/CLOSED_LOOP_STAGE_DECOMPOSITION.md`。
4. 明确引用的训练manifest、report、checkpoint receipts、诊断JSON与评估episode；不要遍历所有run或加载全部模型。
5. `src/manipulation_lab/{learning,dataset,evaluation,specs,confirmation_stats}.py` 及相关测试，仅在实施步骤需要时读取。

规划时HEAD：`09ce5bc58def398023fb3a68029cb8059386a89c`。工作区已有多项并发开发和文档改动；执行前记录当前diff，保留全部无关修改。计划不要求git pull、commit、push、worktree或安装新框架。

关键输入定位：

| 类别 | LAB内相对路径/规则 |
|---|---|
| 发现阶段E10 | `reports/m1_transport_20260925/experiment_004/` |
| 优化种子复验 | `reports/m1_transport_20260925/experiment_005/` |
| 已结束独立确认 | `reports/m1_transport_20260925/experiment_006/` |
| 确认队列 | `datasets/m1_c7_queue_20260925_001/bundle.json` |
| 确认训练 | `runs/training/m1_c7_seed879101_20260925_001/`，另两seed为879111、879121 |
| 确认闭环 | `runs/evaluation/m1_c7_seed879101_home_20260925_001/`，另两seed同规则 |
| 确认诊断 | `experiment_006/TEACHER_DIAG_seed879101.json/TEACHER_DIAGNOSTICS.json`，另两seed同规则；注意带.json的上级是目录 |
| 阶段轨迹诊断 | `reports/m1_transport_20260925/analysis/CLOSED_LOOP_STAGE_DECOMPOSITION.md` |

发现阶段的877111曾有checkpoint重命名失败后的退役/重跑，路径命名不规则。**从experiment_005记录和相应receipt解析明确的最终run**，不能用`latest`或按mtime猜哪个模型最好。退役运行仍计入技术失败与资源消耗，不重复作为独立优化seed。

## 2. 已核对事实：不要继承过强解释

### 2.1 最新确认结果

本次直接读取三个明确训练report、12条episode JSON和确认教师诊断JSON，未加载权重、重跑模型或验证全部trace哈希：

| seed | 更新完成 | validation L1 | test dx raw幅度比 | test dx raw MAE | lifted记录 | home成功 |
|---|---:|---:|---:|---:|---:|---:|
| 879101 | 10000 | 0.408944 | 0.005269 | 0.081190 | 0/4 | 0/4 |
| 879111 | 10000 | 0.105287 | 0.255835 | 0.065466 | 2/4 | 0/4 |
| 879121 | 10000 | 0.579986 | 0.001147 | 0.077874 | 0/4 | 0/4 |

诊断test分母：每seed354帧，dx移动帧30。报告中25.55%来自clip口径附近，raw为25.583%；两者都过25%门，但新对账必须明确使用原预注册指定的口径，不混用后选择更有利者。

879111的两次policy_failure与两次timeout都保留，不能因出现抬升就忽略越界。其余两seed为四次timeout。三seed终点判定依然是1/3而不是通过；没有新CubePlace成功。

### 2.2 当前证据支持的保守解释

- E10发现阶段三seed中两个达到教师dx门并出现抬升；确认阶段仅一个复现。支持**学习结果存在较大种子间差异**，不证明整个策略族有固定50%失败概率。
- 六个已观察模型的低L1与较强dx表现相伴，是事后相关线索；不能直接证明两个优化吸引盆、排除数据影响，或把L1<0.2当部署/筛模型规则。
- 发现阶段与确认阶段来自不同队列，且报告混用validation/test dx评价，不应把3/6简单当同一总体的精确重复试验。
- 原曝光阶梯显示同一发现配方下离线能力随更新变化，但“曝光是唯一主因/完全确立”过强；未解决的闭环失败和跨队列/seed变化必须保留。
- 只有两条E10搬运后失败轨迹，不足以证明普遍系统偏差或“提前松爪”。夹爪闭合时物体离手可能是滑落，必须查时间序列而非末帧。

## 3. P0：建立新事实索引，修正可复算的表述

输出新的 `EVIDENCE_LEDGER.json` 和 `CLAIM_CORRECTIONS.md`，保留旧报告原字节。每条结论包含来源文件hash、队列、优化seed、checkpoint step、输入合同、评价分区、reset窗口、指标口径、分母、技术失败、预注册/探索属性及证据强度。

必须处理以下已发现问题：

1. **输入维度**：当前 `TASK_REFERENCE_CONTRACTS` 中goal_position_v1为2个值拼入6维state，即8维；goal_object_position_v1为4个值，即10维。若报告写goal-only10维，核对实际冻结config及state输入权重shape再给勘误，不能只看当前源码就追溯断言所有历史模型一样。
2. **显式真值通道**：新方法已使用simulator_geometry目标输入，部分R3还使用物体位置。不能沿用旧“纯RGB+本体、无特权信息”的能力描述。重建每个run的训练/推理字段与来源，R1通道被忽略的空转实验不作为有效干预证据。
3. **Wilson区间**：标准95% Wilson（z≈1.96）2/3约[20.8%,93.9%]，3/6约[18.8%,81.2%]，1/3约[6.1%,79.2%]。experiment_005的[11%,98%]和006合并的[11.8%,88.2%]不是上述Wilson值。本次已用公式复算；下一方补统计回归与来源说明。合并3/6区间仅作描述，不消除队列/评价分区差异。
4. **方向术语**：dy是桌面y方向，dz才是垂直高度；历史“dy垂直轴恢复”须在新摘要中纠正。
5. **阶段统计**：不要再用已校正的transport5.8%推断根本瓶颈；用专家phase语义校正值和对应分母。数据设计、帧采样、曝光数是不同变量。
6. **假设否证范围**：把“所有通道/剂量/容量假设全局被否定”改为“在已测配方/预算/队列/seed下没有达到预定信号”，不因预注册解释过强就照抄因果结论。
7. **test访问历史**：区分完整性审计读文件与模型预测/调参。C7test已经用于确认；不再称其从未打开，也不在后续开发中反复计算它来选择方法。

更新支线README的当前事实摘要或新增支线索引，指向本计划与新ledger；保留历史报告、主线论文和其他Agent修改。对涉及论文的可发表文字使用专业英文；本交接说明可中文。

P0验收：所有新摘要的数字有机器可读来源；没有把旧阶段的“下一步发车”当新授权。无需重跑全部训练或教师诊断。

## 4. P1：已有发现数据上的学习稳定性诊断

目标：区分“初始化/输入未被利用”“优化过程未学到稀疏动作”“学到离线动作但闭环误差累积”。不要预先把warmup当答案。

### 4.1 样本和防止确认集反馈

主开发输入限定发现队列及877101、877111、877121三个已完成模型；从各自manifest解析明确数据集和checkpoint，不对confirm队列新跑预测，不拿879xxxtest选择超参。

C7已有summary只用于记录确认失败和提出新问题。后续如确有必要挖掘C7轨迹，必须单独声明其将成为exploratory材料，未来确认更换全新队列/窗口；不能再把同一确认集认证新方法。

### 4.2 工作内容

- 先用保存的loss、grad norm、采样trace、预算阶段计时与checkpoint receipt建立三条训练过程曲线。查看保存日志是否含重建/KL/lr；没有的列标unknown，不从总loss反推。
- 核对三seed样本剂量、通道实际接入、参数shape、optimizer参数组、task/reference合同、初始化和运行runtime；技术重跑与不同模型因素明确列出。
- 仅在获得模型推理授权/资源窗口后，选每个发现run已存在且三个都有的预定step（建议0、1000、5000、10000，缺失则报告，不补训练）。在同一固定train/validation教师帧panel上检查输入敏感性、水平运动误差、幅度与动作offset0–3。panel在读这些checkpoint预测前固定，包含全部8个动作阶段、正负x和夹爪转换，列出真实ID/帧号。
- 同一panel计算零动作及训练中位数基线；分运动/静止、dx/dy/dz/gripper、队列/seed/step/offset，避免只看总体L1。先复用已有全帧诊断；新增推理必须注明覆盖范围，不能panel冒充全集。
- 控制打乱RGB/本体/目标通道时保持其余输入不变，报告预测差异。低差异只说明这个panel的敏感性低，不证明全模型忽略视觉或因果机制。
- 不把L1<0.2或>0.4用于删seed、选checkpoint、重启训练或验证“模型会成功”。若要研究这个分类线索，阈值是事后提出，须用新的预注册数据评估，不在当前六个模型上宣称预测器已有效。

输出：`DISCOVERY_RUN_MATRIX.csv`、`TRAINING_TRAJECTORY.csv`、`TEACHER_PANEL_SPEC.json`、`CONDITIONING_DIAGNOSTICS.json`、`HYPOTHESIS_DECISION.md`。

完成条件：指出当前最值得验证的一个机制、支持证据与竞争解释，或明确“现有记录不足以识别”。本阶段不要求正结果。

## 5. P2：用原发现闭环trace区分未抓取、滑落与释放误差

只读experiment_004/005指向的home轨迹，不新跑rollout。按原成功检查器重建事件：双指接触、带接触抬升、持物运动、离手、接触桌面、夹爪命令与实际开度、离手时及最终目标误差、稳定保持。

必须分开：

- 末端未对准而无双指接触；有接触但未抬升；抬升后滑落/碰撞；按张爪命令释放但落点错误；落点合格但撤离或稳定门失败。
- `jaw_open`布尔/原始关节角和action[3]的含义，不用最终jaw状态反推此前离手原因。
- 原任务成功门与探索里程碑。原报道用z>0.02的启发式抬升不应替代规格内约30mm离桌高度及接触历史条件。
- 两条有相似偏差的轨迹只称有限样本的同方向误差。归因目标通道利用不足、控制延迟或摩擦滑落均需进一步证据。

输出逐episode事件时间、判据版本、错误向量、失败分类及无法判定原因；可导出已有RGB帧/GIF，不重渲染、不补画。纯数据重建不使用特权信息生成学生动作。

P2和P1共享输入事实但回答不同问题；不把提高离线幅度当作放置链路修复。

## 6. P3：只准备一个下一实验，不立即扫参

根据P1/P2证据从下列分支选一项，其余保留候选：

| 观察证据 | 唯一干预候选 | 必须保持不变 |
|---|---|---|
| 早期优化轨迹分离、梯度/参数更新有明确问题 | 固定峰值lr下新增预定linear warmup；不同时引入cosine/更长训练 | 数据、模型、task_reference、采样、最终更新数、seed配对、成功门 |
| 输入实际未接入/训练推理合同不一致 | 接口修复与最小回归，先不做方法比较 | 保存旧失效身份，不把旧空转当阴性机制实验 |
| 预测随状态弱变化但优化无异常 | 表征或可观测性单因素方案，先明确新合同 | 不增加目标与物体真值后仍称纯视觉；不混改模型和剂量 |
| 离线充分而滑落/释放主导 | 一项时序或控制执行假设，开发正负例 | 不放松18mm落点/抬升/释放/稳定定义 |
| 证据不能选择 | 交付diagnosis_inconclusive和最小追加观测需求 | 不凭经验轮流扫LR、种子、曝光、模型 |

默认不再追求“更多更新总会学会”。若选择warmup，这只是待证实机制，不是本计划认定的修复。

提案最少含：两个arm、同一发现训练池或新的开发队列、完全配对初始化与sampler seeds、固定最终checkpoint、天然评价分布、预算、统计单位、失败处理和新run路径。比较器不得要求不同arm的training_identity完全相同，应验证明确允许的唯一差别，不削弱其他身份检查。

建议第一次只做**一对有界开发arm**检验方向，不称稳定性改善已证实。上限候选为双方各10000更新，具体活跃秒cap用最新该配方完整阶段计时估算并在授权前固定；无测量/无授权则不填假预算、不运行。只有新预注册允许且开发信号成立时才推进至少多个配对seed的稳定性研究；不能在一个seed失败后临时增加到“多数通过”。

若使用完整10000更新成本不合适，提案可共同减少updates，但必须改变研究问题为短程机制诊断，不能与旧10000模型作同预算结论。不恢复任何历史预算耗尽/退役run继续追加。

成功标准分层：

1. 合同修复的单测/真实短预演通过。
2. 预注册同budget离线指标增益，同时报告所有轴与静止误差代价。
3. 原任务闭环完整成功及分母；抬升只是里程碑。
4. 新seed/新队列上的重复性与独立确认。单队列内多个优化seed不等于多个独立数据队列。

不得把0/4之后新增一次成功视为稳定能力，也不把“3/5通过”当普遍科学标准。正式能力门需在新结果前按实际用途、精度和成本确定。C5空间大矩阵继续关闭；C7旧确认结论固定为失败，未来新研究另编号，不重开旧C7。

## 7. AI执行顺序与交付门

| 步骤 | 允许动作 | 退出证据 |
|---|---|---|
| P0 | 元数据/已保存指标核对、新勘误与事实索引 | 来源hash、维度/统计/分区口径一致 |
| P1a | 离线loss/trace/recipe审计 | 三发现seed过程面板，缺失数据明确 |
| P1b | 获准资源后的固定panel模型推理，无optimizer | panel/模型身份、指标、输入敏感性与限制 |
| P2 | 原发现trace事件重建与已有RGB预览 | 可追溯事件表，分类可重算 |
| P3 | 最小修复代码或一个研究提案、针对性测试 | 唯一干预、失败规则、配置草案、预算和启动授权边界 |
| P4 | 仅在具体新发车授权后执行提案 | 新run、全部阴性结果、原始记录和分母 |

“按计划开发”允许独立代码、离线分析与必要局部测试，不等于授权研究训练。正式launch/collect、模型优化长跑和rollout按根AGENTS执行。只读资源scope沿用支线已有实现及当前用户边界；不调用shared_project检查N9，不改资源白名单放行未知进程。STOP/存活writer/冻结身份漂移出现时停受阻步骤，继续可独立进行的只读整理。

优先必要测试，不重复已过且未受影响的整套训练或工程微预演：

- Wilson的已知手算例、边界n=0处理、分母和队列标签；注意配对统计函数的条件区间不能冒充总体成功差置信区间。
- 事件分类负例：闭爪滑落与主动开爪、短暂触地、无接触的弹起、目标附近仍夹持、停止后才稳定。
- train/validation与test访问隔离，用文件打开spy验证，不只是靠文档声明。
- 如果改变学习率/优化器状态，checkpoint恢复保存scheduler与RNG，恢复对照验证参数/optimizer/采样序列；只改离线报告则不跑真实优化器。
- 新接口未知值/shape拒绝、task_reference实际进入模型的敏感性测试，避免重演R1“字段存在但模型忽略”。

## 8. 输出合同与版本保护

建议输出到新的唯一目录：

```text
LAB/reports/post_confirmation_20260925/<id>/
  EVIDENCE_LEDGER.json
  CLAIM_CORRECTIONS.md
  DISCOVERY_RUN_MATRIX.csv
  TRAINING_TRAJECTORY.csv
  TEACHER_PANEL_SPEC.json
  CONDITIONING_DIAGNOSTICS.json   # 未推理时status=not_run
  CLOSED_LOOP_EVENTS.csv
  HYPOTHESIS_DECISION.md
  NEXT_EXPERIMENT_PROPOSAL.md
  TEST_EVIDENCE.md
  DELIVERY.md
```

每份机器可读产物至少含schema_version、status、purpose、input paths/hash、source版本、分区/样本选择、分母、缺失与局限。比较结果不存在时用null，不提前填写PASS。未运行步骤给明确原因和实际可执行重入命令，不让下一Agent再次猜目录。

旧RESULT、预注册、模型、data、test报告保持只读；勘误单独写并在新索引链接。支线README当前摘要需更新到experiment_006，不以早期“未发车/0/4”概括最新事实。默认操作菜单不得指向会重复创建已完成run的旧入口；如仅需说明而不改菜单，明确告知旧BAT身份不可再次使用。

本计划中的候选脚本名、新报告和实验配置尚未实现。执行方必须区分现有命令与待开发接口；在给用户发车命令前验证`--help`、参数透传、明确路径和资源门。不要直接执行旧A/E去补C7，也不要创建新的常驻看门狗。

## 9. 给下一 Agent 的可复制提示

> 执行 `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/plans/20260925_post_confirmation/NEXT_EXECUTION_PLAN.md` 的开发与离线诊断部分。当前C7为确认阴性：1/3种子过预设终点，home0/12；不要重开旧预算/采样/确认流程。先重建事实ledger与统计/输入维度勘误，然后在发现阶段877xxx既有数据上做训练过程与闭环事件诊断，确认test不用于调参。不要把六seed分离认定为优化双峰因果，也不按L1筛最好seed。仅选择一个证据驱动的后续干预提案，具体研究发车需新授权。保留所有旧结果与并发修改；不访问N9、doastra或修改只读lerobot。交付每项实际验证、未执行原因、明确路径和下一重入步骤。
