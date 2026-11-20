# M1 曝光阶梯（研究队列，1000/3000/5000 updates）预注册协议（先于结果写定）

日期：2026-09-25  
状态：**预注册完成，代码与配置就绪，未发车**  
发车方式：双击 `Start_M1_Exposure_Ladder.bat`（每阶段含 --execute，需用户授权启动）  
上级计划：`plans/20260925_m1_phase_balanced/M1_EXPERIMENT_DESIGN.md` §3 预注册下一步①

## 1. 科学假设

**M1-V1 已确立**：dx 信号帧覆盖 +37%（4.0→5.5 帧/集）使同配方同通道 dx 幅度比 0.253%（R2）→ 1.44–5.69%（3 seeds，1000 updates）。

**本阶梯假设（H7）：** 在 M1 分布的研究队列上，**训练曝光**（1000→3000→5000 updates，同种子同数据的前缀阶梯）是 dx 幅度比的主要剩余约束。若 dx 随曝光单调上升并在 3000–5000 处过 25% 门，则"覆盖×曝光"组合是通向 home 成功的路径。

## 2. 设计

### 2.1 研究队列（独立于开发队列）

| 项 | 值 |
|---|---|
| 采集 | `collect --config configs/m1_research_collect_20260925_001.json --execute`（runs/expert 树，research purpose） |
| reset profile | `m1_transport_v1`（唯一被研究采集批准的 profile，20/20 已验证） |
| 种子 | **877000–877019（全新，独立 reset 几何）** |
| 数据集 | `datasets/m1_research_20260925_001`（bundle purpose=research 自动继承） |
| split | split_seed 82001，12/4/4 |
| 数据门 | 20/20 success；dx 信号帧/集 ≥5.0（同 M1 开发队列门）；train dx 运动帧占比 ≥0.08 |

### 2.2 曝光阶梯（单因素 = updates）

| 臂 | updates | 配置 | run |
|---|---|---|---|
| E0 | 1000 | `configs/m1_exp1000_train_20260925_001.json` | `runs/training/m1_exp1000_20260925_001` |
| E3 | 3000 | `configs/m1_exp3000_train_20260925_001.json` | `runs/training/m1_exp3000_20260925_001` |
| E5 | 5000 | `configs/m1_exp5000_train_20260925_001.json` | `runs/training/m1_exp5000_20260925_001` |

**不变量（跨臂逐项相同）：** seed 877101、sampler_seed 877102（同种子同数据 ⇒ E0 是 E3/E5 的确定性前缀）、dim128、goal_position_v1、uniform 采样、batch 4、lr 1e-4、chunk 16、home 评估种子 875300–875303。

**目的代码门（本次准备的三处守卫开启，均有测试）：**
1. `learning.py`：research 训练允许 task_reference（goal_position_v1；契约表仍拒绝未知通道）
2. `runner.py`：research 采集允许 m1_transport_v1（仅此 profile；c3 仍 development-only）；守卫前移至根路径检查之前（fail-fast，可测）
3. `__main__.py` collect：配置接受可选 reset_profile 键

**保留不动的门：** research 训练仍要求 research 数据集（"Development data cannot enter formal training"）；research 仍禁用 manipulation_lab scope；research 评估要求 research 训练身份。

### 2.3 附带收益（预注册说明）

E0（研究队列，1000 updates）与 M1-V1（开发队列，1000 updates）的对比是**队列级复制**：不同种子几何、同分布。若 E0 复现 1.4–5.7% 量级，则 M1 数据效应获得独立队列证据（L1-C 方向）。

## 3. 预注册判据（不许看结果再改）

1. **validation dx MAE** ≤ 0.75（每臂）
2. **validation dx 幅度比** ≥ 0.25（每臂；主门）
3. **home ≥ 1/4** 成功（每臂，seeds 875300–875303）
4. **单调性（非门）**：dx 幅度比 E0 < E3 < E5 视为曝光效应方向性证据

### 3.1 解释规则

**E5 过全部门：** 曝光是剩余约束 ⇒ 在 E5 基础上多 seed 复验 → 可重复则进入 C7 设计。
**单调上升但 E5 未过门（如 5%→12%→20%）：** 曝光有效但 5000 仍不足 ⇒ 候选 10000 updates（新预注册）或覆盖×曝光组合臂。
**E0≈E3≈E5（平坦）：** 曝光不是约束 ⇒ H7 阴性；25% 门现实性重审启动（不调门；重审任务定义与专家动作可达标性）。
**E0 即显著高于 M1-V1 范围（>5.7%）：** 队列复制正面；先记录，再按上述规则解读阶梯。
**负向或非单调：** 记录并怀疑种子/采样方差；唯一允许的追加是同臂第 2 种子（877111）诊断，不换臂。

## 4. 成本

- 采集 ~1–2 分钟 + 建库 ~1 分钟（20 episodes）
- 训练：E0 ~55s、E3 ~160s、E5 ~270s（活跃秒）
- 评估：6 × ~2 分钟
- **总计 < 25 分钟 GPU（独占窗口）**

## 5. 边界

- 研究队列 1 个、单优化种子阶梯；"过门"仍不构成独立确认（多 seed 复验是 C7 前置）。
- test 分区继续隔离；home 评估种子与全部前序实验一致。
- 三处守卫开启的理由与边界已写入测试（`tests/test_research_exposure_paths.py`）；c3 profile 与 manipulation_lab scope 的限制不变。
