# A1 放置末段收敛臂预注册协议（先于结果写定）

日期：2026-09-27  
状态：**预注册与代码就绪；未发车**（发车 = 用户点击 `发车A1.bat`）  
SPEC：`plans/20260927_a1_placement/A1_SPEC_FROZEN.md`（v1 冻结）  
依据：`plans/LATEST.md`、`reports/h8_adjudication_20260926/adj_001/`

## 1. 假设（A1）

H8 交付模型的主要一致失效是 **released_off_target（4/8，释放点距目标 23–35mm）**。以 `phase_balanced` 采样（lower/release 相位帧定向候选，p=0.5）提高放置末段帧的梯度曝光，将使交付模型（重启策略筛选）的 home `recorded_success` 出现 ≥1（H8 为 0/8），且 released_off_target 类别占比下降。

## 2. 冻结设计

| 要素 | 值 |
|---|---|
| 数据 | `datasets/m1_research_20260925_001`（13 train；test 隔离不读） |
| 干预（单因素） | `sampling_mode=phase_balanced` + 冻结清单 `configs/a1_phase_subset_20260927_001.json`（sha256 d6d2fca2…，167/1162 帧 = 14.4% 相位起点；lower 117 / release 11） |
| 配方其余 | goal_position_v1 / dim128 / batch4 / lr1e-4 / chunk16 / updates 10000（与 H8 逐项相同） |
| 种子策略 | 重启策略（规则 P：1k 窗口均值 >0.40 弃用重启），候选池 **879401/879411/879421/879431/879441/879451**，上限 6 |
| 交付目标 | 3 学习种子 × 10000u |
| 评估 | home resets **880300–880303**（开发回归口径，非 fresh test）；教师帧诊断 train/validation（**不读 test**——LATEST.md 口径） |

## 3. 预注册判据（不许看结果再改）

1. **主门：交付 3 学习种子中 home `recorded_success ≥ 1` 者 ≥2/3**
2. **类别门：`released_off_target` 占交付模型全部 episodes 的比例 < 4/8（H8 基线）**
3. 行为随行：lifted ≥1/4 出现率；never_grasped 计数
4. 教师帧三判据照测照报（validation 主口径），但不作为本臂主张

### 3.1 解释规则

**主门 + 类别门都过：** 放置末段曝光假设成立 → 新队列 × 重启策略 × phase_balanced 的确认设计（需后续授权）。
**主门过、类别门未降：** 成功出现但机制存疑 → 逐 episode 复核，不宣称归因。
**主门未过（0 成功）：** 放置末段采样不是瓶颈 → 转向 never_grasped（接近对准）单因素，或释放机制专项。
**6 候选中学习种子 < 3：** 重启策略在该队列失败 → 记录并回到优化机制研究。
**驱动诊断缺失 = pending_analysis**，不判定科学失败；补诊断后更新判定包（新增分析修订，不改历史）。

## 4. 执行与操作入口（BAT-only）

| 入口 | 语义 |
|---|---|
| `发车A1.bat` | 全新发车（已有 A1 run 时拒绝）——筛选→续跑→评估→诊断全自动串行 |
| `恢复A1.bat` | 绑定已有 A1 状态续跑（已完成单元跳过） |
| `暂停A1.bat` | 任务域暂停：写 `.runtime/a1/STOP` + 当前 run 的 STOP（安全边界），阻止下游 |
| `恢复A1.bat` | 清除任务域暂停并续跑 |
| `监控A1.bat` / `查看A1状态.bat` | 只读：决策日志 + 当前 run 进度 + 判定；无控制键 |

驱动：`scripts/run_a1_placement_arm_20260927.py`（诊断直调 + verdict/JSON 一致断言 + 自愈排队；experiment_007 冻结 driver 不改）。

## 5. 成本

筛选 ~2 分钟/候选；交付种子 ~16 分钟；期望（学习率 ~50–100%）≈ **35–70 分钟 GPU**；上限 6 候选 ≈ 100 分钟。

## 6. 边界

test 分区隔离（筛选与代码准备不读；运行时诊断也不读）；home resets 与 C7/H8 的角色已在 SPEC 声明（开发回归口径）；判据冻结于发车前；驱动诊断缺失 → pending_analysis 不判负。
