# 验收、统计与后续协议规格
版本：20261001-r1｜配套任务：A00–M04  
约定：`MUST` 为本包新版本的验收要求；不将这些要求倒填到历史协议。

## 1. 三类状态必须分离

```text
engineering_status: PASS | FAIL | BLOCKED | NOT_RUN
data_status: COMPLETE | INCOMPLETE | CORRUPT | UNAVAILABLE
scientific_status: NOT_ASSESSED | POSITIVE_DEV | NEGATIVE_VALID |
                   INCONCLUSIVE | TECHNICALLY_INADMISSIBLE | CONFIRMED
```

`test PASS` 不推出 `scientific CONFIRMED`；`data COMPLETE` 不推出 `budget_compliant`；`NEGATIVE_VALID` 不等于工程失败。旧代码中的状态通过适配层映射，不能直接根据退出码猜测科学结论。

新 driver 的建议退出码：0=请求成功完成（状态读取本身也可成功）；2=参数/合同不合法；3=PAUSED；4=BUDGET_EXHAUSTED；5=执行失败；6=被授权/资源/完整性门阻断。**父级仍必须读取结构化 receipt**，不能只依赖这些数字。历史 code=3 的多义性在 legacy adapter 中显式拆解。

## 2. 最小 job 与 receipt schema

以下是 schema 示意。正式冻结时不允许 TODO、UNBOUND、空哈希或字符串代替数值。

```json
{
  "schema_version": "research-job-v2",
  "protocol_id": "string",
  "protocol_digest": "sha256",
  "job_id": "unique-within-protocol",
  "task_id": "pusht-or-cubeplace",
  "task_contract_sha256": "sha256",
  "input_contract_sha256": "sha256",
  "action_contract_sha256": "sha256",
  "source_closure_sha256": "sha256",
  "dataset_sha256": "sha256",
  "cohort_id": "string",
  "optimizer_seed": 1,
  "arm": "string",
  "stage": "train-or-evaluate",
  "conditions": [],
  "budget_active_seconds": 1,
  "authorization_digest": "sha256"
}
```

receipt 至少增加：
`started_at_utc/ended_at_utc/status/updates_planned/updates_completed/checkpoint_sha256/planned_jobs/observed_jobs/eligible_jobs/exclusions/missing_jobs/active_seconds/wall_seconds/budget_compliant/failure_type/parent_job_id/recovery_sessions`。

所有时间非负且有限；所有计数为非负整数；相同 job 不得多重提交。缺失成本使用 null 和 reason，而不是填零。

## 3. 回合计数与完整性

每个预定 eval job 只能属于一个互斥类别：

```text
PLANNED =
  COMPLETED_ELIGIBLE
+ COMPLETED_EXCLUDED_PREPOLICY
+ TECHNICAL_FAILURE_WITHOUT_VALID_OUTCOME
+ INCOMPLETE_BUDGET_OR_PAUSE
+ NOT_STARTED
```

`COMPLETED_ELIGIBLE = SUCCESS + POLICY_FAILURE + TASK_TIMEOUT`。只有经任务协议定义、在有效策略执行过程中发生的失败进入策略失败分母；加载崩溃、丢文件和预算耗尽不能擅自转化为策略失败。

所有成功/失败要能映射到对应 expected seed、condition、task contract 和 checkpoint。未计划的 episode 必须拒绝或单独隔离，不纳入结果。初始成功剔除必须由策略执行前规则决定，并在臂间匹配，不能根据结果剔除困难回合。

**RC1 现实 fixture**：planned=1500，observed=1493；BC 34/493，uniform 0/500，weighted 0/500；一个 run=118/125。这是由已读聚合值构造的测试期望。A02 如果从实际原始字节得到不同结果，应说明差异，不得为满足 fixture 改写真实数据。

## 4. 效应量与配对单位

令 `p[a,c,k,r]` 为臂 a、数据队列 c、优化种子 k、评测条件 r 的有效回合成功率。每个条件先独立求分母；不能因某条件少几个有效回合就默默降低它的权重。

```text
G[a,c,k] = mean_{r in registered shifted conditions} p[a,c,k,r]
H[a,c,k] = p[a,c,k,home]
dG[c,k]  = G[treatment,c,k] - G[control,c,k]
dH[c,k]  = H[treatment,c,k] - H[control,c,k]
dG[c]    = mean_k dG[c,k]
primary  = mean_c dG[c]
home     = mean_c mean_k dH[c,k]
```

结果以百分点（pp）报告。队列和优化种子各自等权。辅助 pooled rate 可提供，但字段名必须不同，不替代上面的主估计。

新对照使用相同 reset 集合，主效应按共同有效且协议允许的配对集合计算；同时报告每臂全部结果及被排除数量。不能通过事后取交集掩盖一个臂的技术缺失：如果缺失破坏完整性门，主确认状态为 incomplete/inconclusive，交集结果只作透明辅助分析。

对称变换下同一 base reset 的多个 shift、同一专家轨迹的多个 frame、同一训练池的多个学生，都不是多个独立数据队列。

### 4.1 RC1 缺失敏感性

主空间表中唯一缺失 cell 为 BC 885002/B 的 y+，已观察 0/18，计划25；其他条件和两个对照的 observed counts 见附件 01。

```text
weighted - BC，等条件/模型权重的 observed shifted difference = -7.25 pp
若其缺失的 7 次结果包含 x 次 BC 成功，0<=x<=7：
planned-denominator difference = -(29 + x) / 400 * 100 pp
范围 = [-9.00, -7.25] pp
```

这是上下界计算，不在最终数据中添加 7 条伪 episode。weighted vs uniform 为零差，不得解释成“weighted 打败/输给 uniform”。

### 4.2 确认阶段统计

开发投资门与显著性检验分开。正式确认需 M02 先冻结：
- 数据队列层目标总体、最小实践效应和 home 非劣界；
- 队列、优化种子、重置的抽样/随机化结构；
- 对两个主要比较的多重性控制；
- 区间/检验方法及其假设；小簇数时的覆盖风险；
- 缺失、技术失败、停止和一次性分析规则。

不能简单把数千个 episode 当独立样本做窄二项区间来证明算法间泛化优势。小样本 cluster bootstrap 也不是自动正确；CPU 模拟必须在合理的簇间方差、队列异质性、种子变异与缺失情况下检查覆盖与功效。

M02 的输入必须包含批准的总预算和候选设计上限。输出 `CONFIRMATION_DESIGN.json` 必须绑定一个唯一设计；如果没有设计满足预设功效/覆盖/成本要求，输出 `UNDERPOWERED_FOR_CONFIRMATION`，不自动扩预算或改主终点。这是合法终点，不是隐藏的未实现步骤。

## 5. 配额、示范、容量与成本单位

保留三种不同外部含义：
- A：`expert_attempt_budget`，专家生成尝试次数。成功与否都耗费一次尝试。
- B：真实已验证合格候选池中的固定示范选择数。
- C：尚无真实合格池时的抽象拟议分配。

本包对历史配对信息 CPU 检查采用 **A：尚未执行的专家生成尝试配额提案**。没有真实合格池不妨碍规划尝试数，只是不允许把它表述成 B。类型 C 的无明确执行单位的抽象槽位不作为本包 D 或2/16的单位。当前 allocator 返回的 `expert_attempt_budget` 外部语义保持不变；“拟议”仅说明尚未兑现，不将尝试数改成示范数。[W04、W33]

若 a、b 为总和均为16的尝试配额向量：

```text
D(a,b) = 0.5 * sum_i |a_i - b_i|
```

单位是“需重新定向的专家生成尝试次数”；2/16 表示至少改变2次尝试的去向，占总尝试预算12.5%。容量必须也是可分配的尝试上限。它不是2条保证成功的示范，不是已实现训练集差异，不代表相同墙钟成本。

若未来采用 B，必须另立 schema，给出合格候选池、无放回选择规则和每 cell 合格容量。A 与 B 不可只改一个注释便混用。当前已关闭的配对信息检查不因此重跑。

## 6. 数据谱系和信息合同

每个示范记录至少包含：

```text
generation_queue_id, attempt_id, reset_seed, base_family_id,
condition_id, source_run, source_trace_sha256, accepted,
split, exposure_roles, task_contract_sha256
```

家族 ID 来源为生成因果关系，不是逐 episode seed。home 与由其平移得到的 shifted episode MUST 具有同一 family。新协议的 train/validation/test MUST 按 family 分割。用于 lambda/tau/阈值选择的材料不可再声称未经查看。

训练时允许的特权标签与部署时允许的输入分别列白名单。PushT 当前白名单仅两路 RGB 与5关节；CubePlace 当前特定配方还含明示仿真 goal reference。专家轨迹的物体/末端真值可用于已批准的 train-only 配对，不由此取得部署输入资格。

ESS 字段必须命名 `weighted_pair_ess`，另报告 `n_base_families/n_episodes/n_pairs/n_windows`；禁止写“ESS=283.5，故有283份独立示范”。

## 7. 动作与数学验收

### 7.1 PushT 固定 chunk 锚点

```text
e_t = FK(q_t)
delta[t,h] = absolute_action[t+h] - e_t
decoded[t,h] = e_t + predicted_delta[t,h]
```

同一 chunk 全部 h 使用观测 t 的一个锚点，不能中途随着机器人动作重新锚定。queue refill 才绑定新锚点，reset 清空。decode 与 normalize/inverse 各一次。

合成 float64 round-trip 绝对误差应 <=1e-12 m；实际 float32 适配采用现有1e-6 m容差。FK 对记录位置的1e-3 m工程容差是既有 admission 规则，不当成新测量。joint/actuator 映射需要显式验证。

### 7.2 CubePlace 顺序增量

```text
u = clip(denormalize(policy_output), -1, 1)
controller_target[t+1] = controller_target[t] + 0.008 * u[:3]
```

上式描述命令目标，不等于测得 EE 位置。若选择一个没有历史 command target 的几何代理，schema MUST 用 `proxy` 标识，不能继续命名 `executed_ee_trajectory`。

单位、clipping、IK 可达性失败、gripper 符号和 reset 初始控制状态必须各有 fixture。不能将姿态/动态忽略在文案里却声称完整物理重建。

### 7.3 新候选的统一一致性定义（仅为新版本提案）

优先以 PushT 的**实际绝对 XY 命令**定义，避免旧 CubePlace 重建混淆。设配对 i 的两侧部署路径预测在物理单位下为 `A_i`、`B_i`，已知场景位移为 `delta_i`；每侧动作序列都已按该任务正确解码。

```text
m[i,h] = valid_home[i,h] & valid_shifted[i,h] & registered_alignment_mask[i,h]
z[i]   = sum_h m[i,h]
r[i,h,d] = (B[i,h,d] - A[i,h,d] - delta[i,d]) / S[d]

ell[i] = sum_{h,d} m[i,h] * abs(r[i,h,d]) / (2*z[i])  when z[i]>0
eligible_pair[i] = (z[i]>0) & registered_pair_quality[i]

L_cons = sum_i w[i]*eligible_pair[i]*ell[i] /
         sum_i w[i]*eligible_pair[i]
```

`S[d]` 是该训练池固定、两臂共享、严格正的物理 action scale（单位 m），因而 `L_cons` 无量纲。S 的来源与 std floor 必须冻结；不能在测试集或每个臂各自拟合。

无有效 pair 或总权重为零时返回可微零，并记录该批次支持为空；若整项训练支持不足则触发准入失败，不能靠正则退化为 BC 后仍声称检验了机制。

`L_total = L_BC + lambda * L_cons`。PAIRED_BC 的 lambda=0；uniform 的 w=1；weighted 的 w 来自冻结训练专家关系缺陷。uniform 与 weighted 的 lambda 相同。该 reduction 与旧实现不同，必须使用新 protocol ID。

**tau/权重提案**：仅用训练家族、按同一命令/对齐/horizon 定义计算专家 chunk 的物理残差幅度，令 tau 为其预注册中位数且下限1e-3 m；`w=exp(-(defect/tau)^2)*quality_mask`。是否可实现真实 chunk 对齐必须先经数据准入；不得拿当前帧的 EE 位置缺陷冒充整个命令 chunk 的证据。与旧 RC1 的校准值不通用。

关键测试：
- 各坐标都有非零项的 fixture，区分全元素 L1、矩阵1-范数和均值。
- 修改 padding 的预测/标签不改变 loss，padding 梯度全零。
- 所有 w=c>0 时等于 uniform；w=0 或 lambda=0 正确退化。
- 改变专家动作不改变“已定义的部署 forward”预测；监督训练 loss 当然允许变化。
- 平移两侧预测同一常量不改变残差；只改变一侧按定义响应。
- horizon 变长时不能因为重复 padding 获得更大损失。
- 交换两侧并同时取负 delta，得到相同 L1。
- 恢复前后 pair IDs、weights、mask、sampler RNG 一致。

## 8. 成本、暂停与 source closure

同时记录三种成本，不互相替代：
1. 专家尝试数、合格示范数、训练窗口数；
2. 模型 updates、样本曝光、forward 数、checkpoint/validation 次数；
3. active seconds、wall seconds、CPU/GPU/磁盘峰值及数据准备/恢复开销。

预算身份一旦耗尽不能“resume 加时”伪装同一个 run。所有启动/加载/验证/训练/评测/保存的计入口径必须说明，不能只算训练 kernel。为最终 checkpoint 与日志预留资源；磁盘不足时阻断发车，不自动删除旧证据。

source closure 显式列出所有影响执行与分析的文件。更改 driver、跨目录 helper、任务 predicate、normalization 或库源码均必须影响相应 identity。外部文件可只读引用，但必须有哈希和获取说明；缺少字节的历史身份保留 provenance limit。

## 9. 测试矩阵与可机读验收

| 测试组 | 代表反例 | 通过要求 |
|---|---|---|
| `test_inventory_coverage` | 未跟踪脚本、坏 JSON、不可读文件 | 不静默遗漏，分母正确 |
| `test_result_reconciliation` | 118/125、重复 job、混 task/radius | 不完整不改写为完整 |
| `test_authorization_dispatch` | 无参数、缺授权、digest 不符 | 不启动 worker |
| `test_stop_and_lock` | 两父级并发、外来锁、根 STOP | 单 writer，保护不中断 |
| `test_budget_state` | 耗尽后 resume、时间口径缺失 | 不自动追加预算 |
| `test_lineage_splits` | home/shift 同家族跨 split | 准入失败 |
| `test_action_contract` | 双 normalize、中途 re-anchor | 检测或拒绝 |
| `test_schedule_identity` | paired-BC 偷换 uniform sampler | 逐 update 不等即失败 |
| `test_loss_reference` | pad、零权重、矩阵范数差异 | reference/Torch/梯度一致 |
| `test_serving_latent_path` | GT actions 改变部署预测 | 拒绝混入部署分支 |
| `test_resume_equivalence` | sampler 状态缺失 | 不恢复为“等价” |
| `test_source_closure` | 只修改 Python driver | identity 必变化 |
| `test_protected_tree` | 修改历史 run/外部依赖 | 拦截并报告 |

CPU 浮点 fixture 默认 `rtol=1e-6, atol=1e-7`；动作物理 round-trip 使用第7节专用容差。精确随机状态/样本 IDs 使用完全相等。不同硬件的跨平台浮点一致性不能用本机确定性测试冒充。

`TEST_REPORT.json` 输出 test ID、collected、status、actual/expected、environment、duration、artifact hashes、原始错误；未运行写 NOT_RUN，依赖缺失写 BLOCKED，不写 PASS。

## 10. P-B｜RC0 跨队列复验提案

此节所有数量与门槛均为**新提案**，不是现成冻结配置。

| 字段 | 提议值 |
|---|---|
| protocol | `L1_RC0_COHORT_REPLICATION_V2` |
| task | PushT；原任务成功判据、两RGB+5 joints |
| 数据 | 2 个新生成队列；每队列固定最多40次 home 专家尝试 |
| 资格 | 每队列需至少29个合格且不同 family 的示范；不足停止，不追加 |
| 选择/split | 事前固定 hash 排序选择29个：24 train、5 validation；多出的合格样本保留但不使用 |
| arms/seeds | ABS、EE_REL；每队列2个新优化种子，共8模型 |
| 训练 | 继承已验证 RC0/V3 配方，5000 updates；共同 schedule/增广流的修订明确登记 |
| 评测 | home、joint x/y ±20mm；每学生每条件50次尝试，共2000 |
| model selection | 固定最终 step_005000；validation 不用于挑 checkpoint |
| 投资门 | 总 mean dG>=5pp；每队列平均 dG>0；总 mean dH>=0；每 cell 共同有效数>=40 |
| 封顶申请 | 10 active hours，全链成本；仅在预测足够且获授权时成立 |
| 重试 | 技术恢复按原身份/剩余预算；不换 seed、不补成固定成功示范数 |

新 seed 必须从结构化占用登记分配，并记录数据/训练/评测用途；不能仅靠数值不同推断统计独立。独立队列表示独立新 reset/采集家族，不宣称来自不同专家算法或不同硬件。

## 11. P-C｜CubePlace 基线能力修复提案

| 字段 | 提议值 |
|---|---|
| protocol | `C_BASELINE_COMPETENCE_V2` |
| 进入 | A09；无活跃重负载；离线诊断结果已冻结 |
| 单一因素 | 优先确定的合同错误修复；否则仅固定预训练视觉初始化 vs 随机初始化 |
| 数据 | 一个新冻结的合格家族分割池；两臂完全相同；不为此扩充到500 |
| 输入 | 原指定 RGB+6 joints+明示 goal reference，不悄悄增加其他真值 |
| arms/seeds | 2 arms×2 seeds=4模型 |
| 训练 | 10000 updates；其余配方在冻结前继承并逐字段核对 |
| 评测 | 每学生50 fresh home，共200次 |
| 资格门 | 候选两种子各>=10/50，且平均相对对照>=10pp |
| 封顶申请 | 2 active hours；包含新准备/恢复成本；预测不够则不准入 |
| 结果用途 | 仅学习能力资格，不直接构成新空间泛化方法 |

两种“单一因素”不能同时实施，也不能先看一种的结果再自动跑另一种。预算或依赖不足就输出 blocked；若修改终点、池、步数或信息输入，需另一个事前版本。

## 12. P-M｜部署路径、chunk 有效性的单候选试点

这是候选实现模板，**新颖性未确定，也没有获得发车授权**。只有 M00 的文献差异、数据支持和实现门通过，才可生成绑定配置。

| 字段 | 提议值 |
|---|---|
| protocol | `L1_CHUNK_VALIDITY_PILOT_V2`（最终名称在章程冻结） |
| 首任务 | PushT；不跨用 CubePlace 的旧代理与 tau |
| 数据 | 一组新的、具真实 home/shift 配对并按 family 分割的合格训练材料 |
| 最小对照 | PAIRED_BC、UNIFORM_CONSISTENCY、VALIDITY_WEIGHTED |
| 种子/规模 | 2 新优化种子×3臂=6模型 |
| loss | 本附件第7.3节；common lambda；fixed decode/latent/sampler/mask/scale |
| lambda | 建议先固定1.0且不搜索；若经 CPU 数值尺度准入不成立，停止设计，不在结果后调参 |
| 训练终点 | 5000 updates；最终 checkpoint |
| 评测 | 5 conditions×50 resets×6模型=1500次 |
| 投资门 | weighted 对两个对照的 mean dG 均>=5pp；各 seed 对两个对照 dG 均>0；对两者 mean dH 均>=0；每 cell共同有效数>=40 |
| 封顶申请 | 8 active hours，含配对采集、校准、额外forward、训练评测与恢复 |
| 未达门 | 关闭此方法版本，不加seed、不换lambda、不改权重/终点求通过 |

配对材料不能空泛地写成“待获得”后就发车。M00 必须从实际 collector 和计划任务合同生成固定 attempt schedule，绑定 home/shift 比例、base families、采集上限、资格规则和成本；缺少任何字段则 `METHOD_NOT_ADMITTED`。本包不虚构目前不存在的合格池或精确吞吐。

tau 和 masks 的校准仅使用已登记 train families，不使用 validation/test reset。权重集中导致有效 family 支持过少时，拒绝候选；pair ESS>=25% 只作必要条件，还需冻结 family 支持下限。无法合理制定该下限时，保持设计状态，不让 Agent 自行挑对结果有利的数。

## 13. 正式发车编译器的准入规则

只有以下全部成立，`freeze` 才能输出 `READY_FOR_AUTHORIZATION`：
- 所有科学与操作字段都绑定，包括任务、数据家族、样本量、种子、终点、失效处理、预算和停止规则；
- 所有关键源码、数据和依赖可校验；
- 软件关键门通过且环境资源有真实观测；
- 没有与历史暴露/关闭版本相冲突而未解释的内容；
- 数据不足与预算不足均有无需人为挑选的终态；
- 发车授权仍为 false，等待对应新授权。

“计划完整”不意味着当前资源与数据已经满足。科学上尚待决策的字段必须让编译器阻断，不得用默认值偷偷越过；这正是使 Agent 不偏离方向的机制。
