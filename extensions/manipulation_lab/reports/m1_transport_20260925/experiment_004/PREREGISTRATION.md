# M1 曝光延伸臂（E10 = 10000 updates）预注册协议（先于结果写定）

日期：2026-09-25  
状态：**预注册完成，代码与配置就绪，未发车**  
发车方式：双击 `Start_M1_Exposure_10k.bat`（约 30 分钟 GPU，窗口请保持开启）  
上级计划：`reports/m1_transport_20260925/experiment_003/RESULT.md` 预注册下一步

## 1. 科学假设（H7 延伸）

曝光阶梯已确立：同 seed 877101 前缀序列 dx 幅度比 **0.12%（1000u）→ 1.79%（3000u）→ 7.71%（5000u）**，单调上升 64×，5000 处未见平台。

**H7-延伸：** 10000 updates（同种子同数据的确定性前缀延续）使 dx 幅度比继续单调上升并**达到或接近 0.25 门**。保守外推（每翻倍更新约 2–4× 增益）：10000u 落在 15–30% 区间的概率不可忽略。

## 2. 单因素设计

**相对 E5（`configs/m1_exp5000_train_20260925_001.json`）唯一改变：updates 5000 → 10000。**

| 项 | 值 |
|---|---|
| 数据 | `datasets/m1_research_20260925_001`（**复用，不新采集**——单因素=曝光） |
| seed / sampler_seed | 877101 / 877102（与 E0/E3/E5 相同 ⇒ 确定性前缀家族） |
| 配方 | goal_position_v1 / dim128 / uniform / batch4 / lr1e-4 / chunk16（逐项同阶梯） |
| max_seconds | 2700（E5 实测 596s/5000u ⇒ 10000u ≈ 1200s，2× 余量） |
| 评估 | step_010000 checkpoint，home seeds 875300–875303，purpose=research |

**无代码改动**：research 守卫、task_reference 通道、m1 profile 均已开放并有测试（`tests/test_research_exposure_paths.py`）；updates=10000 < research 上限 40000。

## 3. 预注册判据（不许看结果再改）

1. **validation dx MAE** ≤ 0.75
2. **validation dx 幅度比** ≥ 0.25（主门）
3. **home ≥ 1/4** 成功
4. 单调性（非门）：dx(10000) > dx(5000)=7.71% 视为曝光效应延续

### 3.1 解释规则

**过全部门：** 曝光假设完全成立 → 同臂多 seed 复验（877111/877121，需新预注册）→ 可重复则冻结方法与主终点，进入 **C7 独立确认设计**（新队列/未用 reset/test 分区）。
**单调上升仍未过门（如 12–20%）：** 曝光有效但 10000 仍不足 → 二选一（新预注册）：①20000 updates；②覆盖×曝光组合臂（-x 放大数据 × 10000u）。
**平坦或回退（≤7.71%）：** 曝光效应在 5000–10000 区间饱和 → 增长模型表明 25% 门在该配方下不可达 → 启动**门现实性重审**（不调门；重审任务定义、专家动作谱与配方族），同时汇总全部证据进入方法论文轨道。
**越界行为（policy_failures）非单调**：记录性观察，不作门。

## 4. 运行身份

- 训练配置：`configs/m1_exp10000_train_20260925_001.json`
- 训练 run：`runs/training/m1_exp10000_20260925_001`
- 评估：`runs/evaluation/m1_exp10000_{baseline,home}_20260925_001`
- 报告：`reports/m1_transport_20260925/experiment_004/`（PAIRED_HOME.json、TEACHER_DIAG_exp10000.json）
- BAT 内 compare/诊断已用直接 python 调用（绕过 run.ps1 的 `--out` 绑定歧义）

## 5. 成本与操作注意

- 训练 ~20 分钟（活跃约 1200 秒）+ 评估 ~5 分钟 + 诊断 ~2 分钟
- **窗口保持开启直到打印完 compare JSON**——上一阶梯的教训：关窗会杀死评估阶段（训练进程虽能 orphan 存活，但评估不会执行）
- 发车前无需空 GPU 门之外的操作；若报 STOP/worker.lock 阻塞，按既有纪律核实后再处理
