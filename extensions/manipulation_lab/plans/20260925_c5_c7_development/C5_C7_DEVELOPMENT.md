# C5–C7 开发状态：可行性、配方消融、确认统计

日期：2026-09-25。状态：**C5/C6/C7 的开发件已就绪；三者都还没有运行许可**（C5 需要 C3 home 出口，C6 需要 C4 剂量结论，C7 需要可确认的终点）。本文记录每项已交付什么、还缺什么、以及各自的启动条件。路径相对 `extensions/manipulation_lab/`。

## C5 空间响应与分配干预

**计划规则**：基础能力（home）未建立前不得开空间矩阵。因此只做可行性预检，不做矩阵。

已交付：
- `src/manipulation_lab/spatial_feasibility.py`：对每个空间条件（home + 4 个 ±10 mm 关节条件）在真实环境里核查——reset 被接受、物体/目标分离 ≥45 mm、目标标记在两路相机视野内（解析投影，标记平面高度 `MARKER_PLANE_Z=0.0005`，因为 trace 的 `goal_pose.z` 记的是 0.012 而渲染圆盘在桌面上）；输出 `c5-spatial-feasibility-v1` 记录，含每个条件要求的 dx/dy 位移。
- `tests/test_spatial_feasibility.py`（4 项）：解析投影与真实渲染帧的绿色质心一致到 <1 px（该测试还暴露并修掉了我自己一处 uint8 溢出 bug）；每个条件都通过可行性三项检查；半径上限 20 mm 的拒绝。
- 复用了 `evaluation.conditions()` 的既有条件定义，没有新造条件。

未做/启动条件：空间矩阵本身（需要 C3 home 出口 + 单独授权）；若将来开矩阵，预检必须作为其第一阶段先过。

## C6 配方、策略家族与机制

**计划规则**：每次只改一个解释因素，报告成本与全部失败；不能同时改日程/网络/数据后声称架构优势。

已交付：
- 配方单因素清单 anchored 在既有 `TrainSpec` 字段（`updates`、`batch_size`、`learning_rate`、`dim_model`、`encoder_layers`、`chunk_size`、`action_steps`、`movement_window`、`motion_branch_probability`）——配方消融**不需要新模型代码**，只需逐步长身份。
- 剂量因素已与采样因素分离（`train_episode_manifest` vs `train_subset_manifest`），避免把帧采样、示范空间分配和剂量混为一个因素。
- `scripts/run_dose_matrix.py` 的模式可复用于配方阶梯（同基线、逐臂、串行、逐臂报告）。

未做/启动条件：具体配方臂（需 C4 剂量结论之后选择最有信息量的单因素）；**第二策略家族（Diffusion）在本支线未实现**——主线 `src/spatial` 有 PushT 的 Diffusion 学生，但支线没有；引入它属于新的实现课题（自己的数据/训练/评估合同），不是“再跑一次”的范围，必须单独授权与排期。

## C7 独立确认与跨任务综合

**计划规则**：以队列为重复单位；冻结方法与主终点；用新队列/未用 reset；确认不支持则降级结论；不重读同一确认集调参。

已交付：
- `src/manipulation_lab/confirmation_stats.py`：Wilson 区间（成功率的保守区间）、**同 reset 配对差**的 Clopper-Pearson 精确区间（只由不一致对携带信息）、预注册用的最小可检测效应（给定 reset 数、power、alpha、alternative，回答“至少要翻转多少个 reset 才可能看见效应”）、以及以队列为重复单位的汇总（合并 Wilson 下界 vs 预注册门，输出 `c7-confirmation-v1`）。
- `tests/test_confirmation_stats.py`（11 项）：已知区间值、区间随 n 收窄、4/4 翻转的保守下界（≈0.40）、无不一致对即无证据、非法输入拒绝、8 个 reset 达不到 80% power 时如实返回“不可检测”、门判定用合并下界。
- 该模块是纯算术，不含任何训练/数据访问，可随时用于设计确认规模。

未做/启动条件：确认集与新队列（需 C4/C6 结论 + 单独授权）；英文独立报告/方法论文条件评估按 S1 之后的流程另行安排，不在本支线自动触发。

## 当前待办与顺序

1. **C4 剂量阶梯**：双击 `Start_C4_Dose_Matrix.bat`（发车前交付见 `reports/c4_dose_20260925/experiment_001/DELIVERY.md`）。
2. 依 C4 结论选 C6 的单因素配方臂，或进入 R3（物体侧参照）。
3. home 出现真实信号后才设计 C3 的多种子/实用门确认；确认规模用 `confirmation_stats.minimum_detectable_effect` 预先排定。
4. C5 矩阵、C7 确认仍各自需要单独授权。
