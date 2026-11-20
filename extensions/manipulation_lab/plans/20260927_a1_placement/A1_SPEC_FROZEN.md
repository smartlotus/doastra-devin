# A1「放置末段收敛」单因素臂 SPEC（冻结稿 v1）

日期：2026-09-27  
性质：SPEC 冻结 + 代码准备。**本文件不构成发车授权**；发车需用户通过 A1 专用 BAT 明确触发。  
依据：`plans/LATEST.md`（下一执行起点）、`reports/h8_adjudication_20260926/adj_001/`（裁定 + 失败定位 + 提案）  
skill 基准：doastra-research（2026-09-26 20:58 版：BAT-only 用户控制、只读 TUI、资源排队、N9 隔离）

## 1. 冻结的研究合同

| 要素 | 冻结值 |
|---|---|
| 失败阶段（单因素靶点） | released_off_target：持物运输未收敛到容差带即开爪（H8 交付模型 4/8，两模型一致，释放点距目标 23.4–35.4mm vs 容差 18mm） |
| 干预变量（唯一改变） | **采样清单**：`phase_balanced` 新采样模式——以「lower/release 相位帧」定向候选清单替换 uniform 的全帧均匀采样；Bernoulli 结构与 motion_balanced 相同（p=0.5 相位候选 / 否则全帧均匀） |
| 配方其余逐项冻结 | goal_position_v1 / dim128 / batch4 / lr1e-4 / chunk16 / action_steps4 / updates 10000 / max_seconds 2700 |
| 数据 | `datasets/m1_research_20260925_001`（12/4/4；test 分区继续隔离，本臂不读） |
| 种子策略 | **重启策略（规则 P 已样本外验证）**：候选池 879401 起步、1k 筛选（窗口 751–1000 均值 >0.40 = 高原弃用）、续跑至 10000，**交付目标 = 3 学习种子**；候选上限 6，耗尽即失败分支，禁止追加 |
| 主门（预注册，validation 分区） | 交付 3 学习种子中 home `recorded_success ≥ 1` 者 **≥2/3** 且 `released_off_target` 类别占比相对 H8 基线（4/8）下降 |
| 次要随行 | 教师帧三判据（validation 主 / test 补充，明确口径）、released 类别迁移表、never_grasped 计数 |
| 评估 | home resets 880300–880303（与 H8 相同，作开发回归口径；不称 fresh test） |
| 诊断 | 每 seed 全分区教师帧诊断；**驱动必须断言 verdict 与诊断 JSON 一致**（H8 教训） |

## 2. 相位帧判定规则（从数据可推导信号冻结）

数据集 episode 仅含 action/observation.state/images——相位从 **action 流**推导（与专家真值无关，学生可学语义）：

```
closed(t) = action[t][3] > 0.5          # 夹爪闭合指令
lower(t)  = closed(t) AND action[t][2] < -0.0005   # 闭合且下降
release_transition(t) = closed(t) AND closed(t+1) == False   # 闭合→张开转换帧
phase_frame(t) = lower(t) OR release_transition(t)
candidate_start(s) = 存在 t ∈ [s, s+movement_window) 使 phase_frame(t) 为真
```

阈值 -0.0005 与窗口 4 为冻结常量；清单构造后由独立验证函数按同一规则重算比对（防漂移）。

## 3. 交付物清单（本 SPEC 的代码准备范围）

| # | 交付物 | 状态 |
|---|---|---|
| D1 | `phase-frame-subset-v1` 清单构造 + 独立验证函数 + 测试 | 本轮交付 |
| D2 | `sampling_mode=phase_balanced` 训练合同接入（TrainSpec + sampling_contract + sampler 分支）+ 测试 | 本轮交付 |
| D3 | A1 新 driver（诊断直调 + verdict/JSON 一致断言 + 自愈排队；experiment_007 冻结 driver 不改） | 本轮交付 |
| D4 | A1 BAT 组（发车/暂停/恢复/监控/状态，控制与观察分离，新建与恢复分开） | 本轮交付（发车不点击）|
| D5 | 6 候选配置 + 预注册文件（判据冻结） | 本轮交付 |
| D6 | 发车后：筛选→交付→评估→判定（自动） | **不发车，不执行** |

## 4. 已知前置（来自 LATEST.md，本轮解决）

- 前置①：experiment_007 冻结 driver 的诊断调用 bug（`-m manipulation_lab` 误用）——**不热改**；D3 的新 driver 以 `直接脚本调用` + 一致性断言修复该类错误
- 前置②：帧级相位清单不存在——D1/D2 解决

## 5. 边界

- 不触碰 N9（BAT/监控/状态/进程均不访问）
- 不改 experiment_007 冻结身份与其报告
- test 分区继续隔离（本臂代码准备与筛选阶段均不读）
- 发车 = 用户点击 `发车A1.bat`；Agent 不代点
