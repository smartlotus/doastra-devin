# M1 加权臂（motion_balanced）结果

日期：2026-09-25  
状态：**实验完成（用户手动发车，seed 876101）；阴性结果，H6 被否定**  
预注册：`PREREGISTRATION.md`（判据先于结果写定）  
上级计划：`plans/20260925_m1_phase_balanced/M1_EXPERIMENT_DESIGN.md`

## 执行摘要

**结论：对水平运动 chunk 加权采样（motion_balanced，p=0.5）使 dx 幅度比恶化 7 倍，而非改善。**

| 指标 | 本臂 (876101) | M1-V1 同种子 (876101) | 判定 |
|------|--------------|---------------------|------|
| dx 幅度比 | **0.31%** | 2.20% | **恶化 7×** |
| dx MAE | 0.0961 ✅ | 0.1003 | 均过门 |
| dx 符号准确率 | 1.00 | 0.61 | 幅度趋零时符号准无意义 |
| dy 幅度比 | 14.1% | 43.4% | 同步恶化 |
| home 成功 | 0/4 | 0/4 | 均阴性 |
| 闭环越界 | 0/4 | 0/4 | 均稳定 |

**按预注册解释规则（"幅度比 <3.3%（≤M1-V1）：曝光分配不是当前约束；记录阴性，H5 的'曝光'分支关闭"）：**
- **H6（训练时曝光分配是 dx 的剩余约束）被否定**
- dy 同步恶化（43%→14%）说明 uniform 采样的全谱覆盖本身重要——把采样集中到水平运动 chunk 饿死了上下文帧的学习

## 运行事实

- 训练：`.runtime/training/m1_mb_20260925_001`，COMPLETE，1000/1000，预算合规（活跃 47.3s），motion_balanced 生效，冻结 manifest sha `a9e8a75a…` 匹配
- 评估：baseline 4/4 policy_failure（未训练）→ home 0 越界、0 成功
- **执行事故（不影响结果有效性）**：BAT 的 compare 阶段因 run.ps1 的 PowerShell `--out` 参数绑定歧义失败，由助手随后用直接 python 调用补完 PAIRED_HOME.json 与教师帧诊断；训练与评估两阶段系用户手动发车完成、未被影响
- BAT 修复：`--out` 阶段改为直接 venv-train python 调用；`collect`/`prepare-data`/`compare` 加入 run.ps1 的 venv-train 路由；BAT 转 CRLF

## 科学含义

1. **约束排序更新**：数据覆盖（H5 部分✅）> 训练曝光分配（H6 ❌）。dx 幅度的剩余约束不是"dx 帧被采样得太少"，而是别的（候选：总曝光量——待曝光阶梯检验；或 25% 门对该配方不现实）。
2. **uniform 采样基线的隐性价值**：C1 历史上 balanced 的离线 dy 改善不能外推为训练益处；本次直接证明其在 M1 数据上对 dx、dy 均有害。
3. 剩余预注册路径：**曝光阶梯（E0/E3/E5，uniform 采样，独立研究队列）**——`Start_M1_Exposure_Ladder.bat`，代码与预注册就绪。

## 证据

- 训练报告：`.runtime/training/m1_mb_20260925_001/TRAINING_REPORT.json`
- 评估：`.runtime/evaluation/m1_mb_baseline_20260925_001/`、`m1_mb_home_20260925_001/`
- 对比：`PAIRED_HOME.json`；诊断：`TEACHER_FRAME_DIAGNOSTICS.json/`

## 边界

单 seed（876101，与 M1-V1 同种子直接配对）、复用 M1 数据、development_only；阴性结果按预注册规则记录，不再对同臂追加种子（规则规定阴性即关闭该分支）。
