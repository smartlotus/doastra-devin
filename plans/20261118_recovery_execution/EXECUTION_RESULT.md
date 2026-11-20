# 恢复研究阶段交付 · 2026-11-20

## 三例反向对照已完成

原 B 线负责人通过 Colab T4 完成同状态续跑。原策略三例均在第 1,000 步超时。换用另一动作头的六步动作后，r06、r07、r08 分别在第 412、258、294 步成功。使用等幅反向动作后，r06 和 r07 在第 1,000 步超时，r08 在第 169 步成功。三例的全部 18 个前缀控制均与已核验的 CPU 记录匹配，778,240 字节归档通过完整回读，Colab 已释放。两批旧 Kaggle 准备已关闭。[九臂终局、交回误差与归档身份](OPENED_CASES_002.csv) · [原始归档独立复算](../../.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/near_goal_intervention/colab/live_20261120/FORMAL_001_INDEPENDENT_AUDIT.json)

反向动作在三例中都降低了交回原头时的位置与偏航误差，却只救回 r08。r06、r07 后来分别达到两个阈值，始终未同时达标。按事前登记的混合结果分支，前瞻试点第四臂采用等幅反向块。三例切点由已知结局选出，部署净收益和损害率仍须从新初态测量。

已另成英文同状态测量稿，列出全部九个分支及反例。[英文测量稿](SAME_STATE_MEASUREMENT.md)

## 前瞻试点

28 条已打开轨迹提供了 1,168 个可用窗口。视觉规则在五条轨迹中触发 11 次，其中 8 次满足离线低位移标签，视觉位移与真实物体位移的相关系数为 0.097。试点保留第 120 步的固定决策时刻，与不干预、频率匹配的随机时机和方向对照配对比较。新试点为设计交付，8 个物理根、两头、四臂的工作量上限为 64,000 个控制和 24,320 个租期秒。逐种子分别报告救回、损害、净收益及分母。暴露资料和样本量只支持可行性筛查。[合同](prospective_pilot_v1/PILOT_CONTRACT_001.md) · [独立复核](prospective_pilot_v1/INDEPENDENT_REVIEW.md) · [开发读数](prospective_pilot_v1/DEVELOPMENT_AUDIT.json)

按合同预定的配对区间，逐种子对低、中、高三档总体不一致率各模拟 100,000 次，并用全部可能的计数表校核均值。八根时，95% 净差区间的半宽中位数分别为 49.78、49.78、62.30 个百分点。该精度仅支持可行性筛查。模拟假设净效应为零，各档不一致率已经包含未触发回合。[精度和成本表](prospective_pilot_v1/PRECISION_SIMULATION.csv) · [复算代码](prospective_pilot_v1/simulate_precision.py)

试点配对判读入口读取每个原生回合的结果和每根会话的耗时，核对 8 根 × 2 头 × 4 臂的 64 个分配位置、初始观察摘要、干预暴露、禁止资源及逐根成本。真实结果需先通过原 B 线的原始轨迹审计。合成测试已覆盖缺失、异常收费及初态不一致。原合同至今没有可评分的前瞻终局。[判读脚本](prospective_pilot_v1/score_pilot.py) · [聚焦测试](prospective_pilot_v1/check_score_pilot.py)

## 实证稿

两个物理初态池共 80 个初态，每个初态有两个动作头、三个执行方式，共 480 条主比较轨迹。六步执行的 59 个成功回合改为逐步重规划后，8 个仍成功，1 个在不同时刻达到两项阈值，6 个仅达到位置阈值，9 个仅达到偏航阈值，35 个两项均未达到。另有 6 个原失败回合转为成功。480 条轨迹中有 129 条在首次同时达标时结束，成功后的保持时长不可估计。相同队列的 12 个主要成功计数已在编码器复用稿补充材料出现，本次修订贡献在于逐对轨迹的去向与终止判读。

480 份 NPZ 与 480 份原始回执均已核对。由坐标重算的位置误差与存档最大相差 2.78 × 10⁻¹⁷ 米。原始轨迹仅存有符号偏航误差，复核使用该序列。配对转移、首次达标及终止读数均与事件表一致。[英文稿](../../papers/20261031_component_attainment_rss2027/revision_20261118/manuscript.pdf) · [复算记录](../../papers/20261031_component_attainment_rss2027/revision_20261118/raw_audit.json) · [作者待决事项](../../papers/20261031_component_attainment_rss2027/revision_20261118/REPRODUCTION.md)

## 当前准入决定

8 个可行性、32 个验证与 128 个确认初态已封存。Colab 在已打开的三个切点重放 414 个控制，双头对完整历史与截断历史的六组动作比较最大差为零。按实测速率和合同余量，每根预计需 3,932.34 秒，超过原定的 2,918 个计算秒和 3,040 个租期秒。原合同未通过时长准入；新初态均未执行。原 B 线负责人继续处理已打开样本上的性能核验及历史初态排除。通过准入后才能测量前瞻净收益和损害。[双头与耗时独立审计](../../.runtime/ab_b_local_20261110/near_goal_colab_causal_prefix_001/INDEPENDENT_AUDIT.json) · [初态核验](../../.runtime/ab_b_local_20261110/near_goal_prospective_root_seal_001/INDEPENDENT_AUDIT.json)

G03/G04 的 50 个历史初态保留了双视图与五个关节值。将原始五关节数组与 168 个封存初态逐对比较，8,400 对全部相同，关节观测可排除 0 对。504 份历史回执均无种子绑定的完整原始物理状态。原合同需要原始快照、等价姿态摘要、采集环境绑定或能证明状态分离的坐标界。若只能使用重建状态，另立条件性试点会改变结果适用范围，需由用户决定。[关节排除复算](JOINT_EXCLUSION_001.json) · [原 B 线准入记录](../../.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/near_goal_intervention/prospective/ADMISSION_EVIDENCE_001.md)

启动实现另需核对两处。封存摘要包含目标四元数，现有回合入口仅比较旧版 native_vector_sha256，该摘要不含目标旋转。应在首次查询前比对同一场景的完整物理初态摘要。每根八条轨迹最多消耗 1,336 次基座查询及 6 次额外查询；如启动资格另需 2 次加载校验，应在分立的资格账上记录，或在新版本合同逐项列入总额。[初态封存函数](../../.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/near_goal_intervention/prospective/seal_roots_worker.py) · [回合入口](../../.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/near_goal_intervention/prospective/pilot_episode.py)
