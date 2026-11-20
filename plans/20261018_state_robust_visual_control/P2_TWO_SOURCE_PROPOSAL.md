# P2 双历史来源 FULL/MASK 开发提案

状态：**PROPOSAL_ONLY_NOT_FROZEN**。这是对原单来源提案的资格修订草案，不是运行授权，也不是对计划门槛的静默放宽。网页审议将原单来源版本判为 `BLOCKED_AS_WRITTEN`；本草案把第二个已存在的历史发展来源作为复制因子，等待科学规划端确认其是否满足 P2 的“来源”定义。

## 为什么要改成双来源

原计划主假设要求数据和其余训练条件匹配，P2 同时要求结果不能由单一来源驱动。一个 DDPM100 FTE 来源、两个 optimizer seed 和 x/y 空间窗口只能回答“单一来源内的开发筛查”，不能满足字面上的多来源要求。x/y 是空间评估窗口，不能重新命名为数据来源。

现在有两个已经存在且身份不同的历史发展来源：

1. **Source A**：`reports/fte_paper_act_baseline_20261017/ACT_DATA_MANIFEST.json`，24 条 train、4 条 validation，DDPM100 FTE 轨迹；训练执行行 5,746 条。
2. **Source B**：`reports/generalization_adapters_20260922/legacy_bundle/bundle.json` 及其 `simulation_expert` shooting-MPC 采集，20 条 train、5 条 validation，训练执行行 1,479 条。原始 RGB、joint_state、qpos、action_xy、质量门和缓存哈希已通过 `reports/state_robust_visual_control_20261018/SECOND_SOURCE_RAW_QUALIFICATION_V2.json` 的只读核验。

两来源的 reset seed 不重合，来源 B 的原始采集器明确记录 `learner_uses_privileged_state=false`；专家规划真值只留在专家／审计记录，不能进入 learner。两来源仍属于历史开发材料，不能称新采集或独立确认；原始来源之间的统计独立性和任务分布差异必须在结果中明确报告。

## 估计量和配对方式

每个来源分别建立一套 train-only state/action statistics。对每个来源和 optimizer seed，FULL/MASK 使用完全相同的 step-0 ACT tensor、采样游标、optimizer、scheduler、更新数、RGB、action、padding、chunk、成功条件和评测 root。唯一干预是归一化后五维 `observation.state` 是否替换为零。

主结果先按来源分别计算 MASK−FULL，再按两个来源等权汇总。不能把 44 条训练轨迹、两个来源或 800 个 episode 当成无条件独立样本；来源是预先登记的复制因子，root 是 root-cluster bootstrap 单位，seed 只作为配对训练重复。

## 暂定运行规模

- 来源：2；optimizer seed：7101、7102；arm：FULL、MASK，共 8 个训练模型。
- 评测：同一 20 个已登记开发 root，home、target_x_m030、target_x_p030、target_y_m030、target_y_p030 五条件；每个 source×seed×arm 100 单元，共 800。它仍是开发评估，不是独立确认。
- 初始成功：在任何策略查询前判定为 invalid，保留注册分母；出现一个就将注册比较标记 `INCOMPLETE`，不换 root、不缩小分母。
- 晋级必须在**每个来源**同时满足原门：ID 差不低于 −5 pp，OOD 平均差至少 +10 pp，root-cluster bootstrap 下界大于 0；两个 seed 和 x/y 窗口方向一致。两个来源分别通过后，才允许讨论跨来源的可复核开发信号。
- 不加入 dropout、GRU、几何监督、目标坐标、RL、辅助损失或新的 action 表示。失败后不追加 seed、root、更新数或早期 checkpoint。

## 数据和实现边界

Source A/B 的原始 action 都是二维绝对 mocap XY，RGB 都是双视角 uint8 HWC 224，state 都是五维 joint positions。两来源不能直接共用统计量：每一来源的统计量只从该来源 train 执行行计算，validation 不参与。P2 运行前必须生成两个不可变 source-specific bundle，并对两 arm 复用。

当前 `masking.py` 只适用于已由 Source A manifest 驱动的 batch；正式 P2 前需扩展为显式 `source_id` bundle 路由，并测试 Source A/B 的 FULL/MASK 四种组合。扩展不能改变已有 source 数组、历史 manifest 或短线 ACT 代码。

## 成本上界草案

历史 ACT 10,000 updates + 200 evaluation units 的实测账本为 preparation 183.593 s、train 5,477.546 s、evaluation 880.437 s；这只作为同环境规划参考。按 4 倍训练与评估规模并保守增加 source-bundle preparation，建议新合同硬帽暂定：prep 1,200 s，training 24,000 s，evaluation 4,800 s，audit 1,200 s，总活动 31,200 s；最终冻结前必须用实际 source-specific bundle 预演核对，不能将线性外推写成实测。

新增持久化预算暂定 12 GiB，保留 4 GiB free floor；8 个模型只保留初始身份、最后两个恢复点和部署权重，原始 source arrays 与旧 artifacts 不复制。当前磁盘和 GPU 准入尚未通过，不能发车。模型／optimizer／scheduler／所有 RNG／sampler／预算必须采用项目现有完整 checkpoint 语义，安全边界在正式 worker 中验证。

## 决策分支

- **QUALIFIED**：规划端确认 Source A/B 满足原 P2 来源语义；source-specific bundle、20 root/5 条件资格、匹配初始化、运行入口和资源帽全部冻结后，才可启动 8 模型开发。
- **BLOCKED_SOURCE**：若第二来源不能满足原计划定义，关闭本草案，等待用户明确修订来源门；不把 x/y 当来源。
- **BLOCKED_BUDGET**：若 8 模型/800 单元无法在硬帽和资源余量内安全运行，保留资格证据，等待新预算决定；不偷偷缩小实验。
- **INCOMPLETE**：任何 initial success、identity drift、mask/preprocess 不一致、nonfinite、OOM、未登记输入或预算耗尽均保留完整现场并停止。

本提案不改变用户的最终目标，也不宣称 P2/P3/P4 已完成。
