# M1 加权臂（motion_balanced）预注册协议（先于结果写定）

日期：2026-09-25  
状态：**预注册完成，代码与配置就绪，未发车**  
发车方式：双击 `Start_M1_Motion_Balanced.bat`（或逐条执行其中命令）  
上级计划：`plans/20260925_m1_phase_balanced/M1_EXPERIMENT_DESIGN.md` §3 预注册下一步②

## 1. 科学假设

**M1-V1 已确立**：dx 信号帧覆盖 +37% 使同配方同通道 dx 幅度比 0.253%（R2）→ 1.44–5.69%（3 seeds）。

**本臂假设（H6）：** 在 M1 数据不变的前提下，**训练时对水平运动 chunk 加权采样**（motion_balanced，p=0.5）可将 dx 帧的每 update 曝光提高约 3×，进一步推高 dx 幅度比。若成立，说明约束在"曝光分配"而非"数据总量"。

## 2. 单因素设计

**相对 M1-V1（`configs/m1_v1_train_20260925_001.json`，seed 876101）唯一改变：**

| 项 | M1-V1 | 本臂 |
|---|---|---|
| sampling_mode | uniform | **motion_balanced** |
| train_subset_manifest | 无 | **configs/m1_motion_subset_20260925_001.json**（冻结，sha256 a9e8a75a…8456） |
| 其余全部（数据/种子/配方/更新数/评估） | — | **逐项相同** |

**机制（既有已测试代码，无新采样器）：** `dataset.motion_candidate_starts` 选出窗口内有水平运动（|dx|或|dy|>0.2）的 chunk 起点（M1 train：201/1070 帧 = 18.8%）；每样本以 p=0.5 从运动起点均匀抽、否则全局均匀抽。dx 运动帧占运动起点的比例远高于全局（9.8%），预期 dx 曝光 ≈3×。

**采样合同自动记录**：algorithm `episode_then_bernoulli_uniform_or_motion_start_v1`，candidate hash 入训练身份。

## 3. 预注册判据（不许看结果再改）

与 M1-V1 判据一致：

1. **validation dx MAE** ≤ 0.75
2. **validation dx 幅度比** ≥ 0.25
3. **home ≥ 1/4** 成功（seeds 875300–875303 不变）

**附加比较判据（非门，防止过度解读）：**
- 相对 M1-V1 seed 876101（dx 幅度 2.20%）：≥1.5×（≥3.3%）视为"曝光分配有效"的方向性证据
- 相对 M1 三种子范围上限（5.69%）：超过则记录新最优

### 3.1 解释规则

**过全部门：** 进入多 seed 复验（876111/876121 同臂）→ 可重复则设计 C7。
**幅度比 ≥3.3% 但未过门：** H6 方向性成立；下一步为曝光×加权组合臂（需新预注册）。
**幅度比 <3.3%（≤M1-V1）：** 曝光分配不是当前约束；记录阴性，H5 的"曝光"分支关闭，转向 25% 门现实性重审。
**单 seed 结果不下结论**；多 seed 复验与 M1-V1 流程相同。

## 4. 运行身份（预冻结）

- 训练配置：`configs/m1_mb_train_20260925_001.json`
- 训练 run：`.runtime/training/m1_mb_20260925_001`
- 评估：`.runtime/evaluation/m1_mb_baseline_20260925_001`、`.runtime/evaluation/m1_mb_home_20260925_001`
- 报告：`reports/m1_transport_20260925/experiment_002/`（PAIRED_HOME.json + TEACHER_FRAME_DIAGNOSTICS.json）
- 教师帧诊断命令（评估完成后手动执行）：
  ```
  .venv-train\Scripts\python.exe -B scripts\diagnose_policy_20260923.py --checkpoint .runtime\training\m1_mb_20260925_001\checkpoints\step_001000 --dataset datasets\m1_transport_20260925_001 --out reports\m1_transport_20260925\experiment_002\TEACHER_FRAME_DIAGNOSTICS.json
  ```

## 5. 边界

- development_only（1000 updates 上限内）、M1 数据复用、单 seed 首跑。
- 预期成本：训练 ~55s + 评估 ~4min，总计 <6 分钟 GPU。
- 不改变 C7 状态评估；test 分区继续隔离。
