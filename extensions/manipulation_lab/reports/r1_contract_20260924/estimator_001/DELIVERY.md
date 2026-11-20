# R1-est 估计器标定与验收门：**FAIL，est 臂不可解释**

日期：2026-09-24。协议见 [METHODS.md](METHODS.md)（先于结果写定）；标定与门结果见 [CALIBRATION.json](CALIBRATION.json)、[ESTIMATOR_GATE.json](ESTIMATOR_GATE.json)、[RUN.json](RUN.json)；脚本 `scripts/calibrate_r1_estimator.py`，模块 `src/manipulation_lab/r1_estimator.py`，单测 `tests/test_r1_estimator.py`。只读两个数据集的 train/validation，test 分区未读；无 GPU、无渲染、无训练。

## 门的结果（预注册阈值：MAE ≤5 mm、p95 ≤10 mm、valid 覆盖率 ≥0.98）

| 数据集 | 分区 | 覆盖率 | MAE x / y (mm) | p95 x / y (mm) | 结论 |
|---|---|---|---|---|---|
| `c3_x_offset_20260924_001` | train | **0.6488**（702/1082） | 3.04 / **6.78** | 8.12 / **19.26** | 不过 |
| `c3_x_offset_20260924_001` | validation | **0.6676**（243/364） | 3.09 / **6.56** | 8.06 / **19.85** | 不过 |
| `cube_place_cohort_a` | train | **0.6590**（2367/3592） | 2.51 / **6.82** | 8.05 / **18.59** | 不过 |
| `cube_place_cohort_a` | validation | **0.6486**（696/1073） | 2.29 / **5.58** | 8.90 / **18.48** | 不过 |

## 关键事实：绑定失败是“可用性”，不是“精度”

20 个候选（`green_floor` 20–60 × `min_area` 8–64）在 train 上的合并指标（`CALIBRATION.json` 全表）显示：

- **覆盖率在任何候选下都 ≤0.6539**，离 0.98 的门极远。约 35% 的帧里绿色标记检不出可靠掩膜（被立方体/手臂遮挡或掩膜碎裂），这不是阈值能修的现象。
- 反过来，**精度本身是达标的**：floor 30–60、min_area 32–64 时合并 MAE x 1.60–2.64 mm、y 2.07–3.52 mm、p95 y 6.1–9.6 mm，全部满足 ≤5/≤10 mm。也就是说，只要标记可见，128×128 的颜色质心加闭式反投影足够准。
- 选择规则按预注册执行（主指标覆盖率 → 次指标 MAE → 更小 floor），选中 `green_floor=20, min_area=8`；该候选的 y 向误差最大（MAE 6.80 mm），这正是“覆盖率优先”规则的代价，报告照实记录，不事后改选。

## 结论与边界

1. **est 臂不可解释**（预注册协议明文：门不过 → 报告并停止，不调阈值、不先跑模型再解释）。因此 R1 阶梯里**只剩 control 臂（已有 C3 试点结果）与 gt 臂**；不得把 est 通道交给任何模型运行。
2. 这不是“相机估计不行”的简单否定：**精度够、可用性不够**。若要让 est 臂成立，需要改变图像分辨率或检测机制（学习式检测器），两者都属于配方/合同变更，必须另起身份、另写预注册门，不在本门范围内补救。
3. gt 臂按 `R1_CONTRACT_DESIGN.md` §2 仍是允许的**诊断上界**：它回答“显式、干净的目标位置参照是否恢复水平动作”，但结论**不得**称为非特权干预有效（它用模拟器真值），必须与可用性问题一起解释。
4. 本次不使用 test 分区，未修改任何 bundle/场景/阈值文件之外的东西；冻结参数已写入 `configs/r1_estimator_calibration_20260924.json`（hash `4c30cb67…`），该文件只服务于将来的新身份，本次不发车。

## 下一步（按计划规则）

按 `R1_CONTRACT_DESIGN.md` §8：继续开发 **gt 臂**的 `observation_contract=v2` 门控改动、v2 bundle、split 恒等性核查、新 plan/冻结清单与 BAT，交用户手动发车；est 臂搁置到有独立身份的那一天。
