# P3b：Diffusion 公开权重剩余 40 位移格补齐 + 与 VQ-BeT 对比

**三句话**：要回答的问题 —— P3 裁决版网格未覆盖的 diffusion 中低幅度（object 全幅度 + goal/joint 12/24/48px）行为是什么，与 vqbet 同格相比谁更强。要跑的东西 —— diffusion_pusht（arm=PUBLIC）在剩余 40 格 × 100 固定种子，Kaggle T4。预计额度 —— ≤12 CU 等效，实际 ~10 Kaggle GPU·h（免费配额，$0）。

## 1. 问题

P3 只跑了 diffusion 的 9 格（原位 + goal/joint@72px），留下 40 格空白：object 全幅度 16 格 + goal/joint 非最大幅度 24 格。P3b 补齐这些格，并与 vqbet 的全网格（P3 已有）同格对比。

## 2. 运行内容

- `run_p3.py --sets diffusion_p3b`：lerobot/diffusion_pusht，arm=PUBLIC，P3b 网格 40 格（object×4方向×4幅度 + goal/joint×4方向×{12,24,48}px），每格 100 固定种子（3000–3383），300 步满回合，DDPM-100 默认采样。
- 执行器：Kaggle batch kernel（T4），pull-mode 从 Drive 拉取；rows 逐格流式回传 Drive 断点续跑。
- 指标全部走 `sprint/lib/goalmetrics.py`；分析合并 vqbet 对比与 goal 族跟随增益（种子层 bootstrap CI95）。

## 3. 结果

**Diffusion 位移格成功率**（每格 n=400，4 方向合并）：

| kind | shift(px) | n | first | hold10 | final |
|---|---|---|---|---|---|
| object | 12 | 400 | 0.630 | 0.450 | 0.207 |
| object | 24 | 400 | 0.677 | 0.505 | 0.228 |
| object | 48 | 400 | 0.640 | 0.448 | 0.223 |
| object | 72 | 400 | 0.580 | 0.450 | 0.233 |
| goal | 12 | 400 | 0.077 | 0.020 | 0.003 |
| goal | 24 | 400 | 0.040 | 0.005 | 0.000 |
| goal | 48 | 400 | 0.000 | 0.000 | 0.000 |
| joint | 12 | 400 | 0.098 | 0.045 | 0.003 |
| joint | 24 | 400 | 0.013 | 0.000 | 0.000 |
| joint | 48 | 400 | 0.005 | 0.003 | 0.003 |

**与 VQ-BeT 同格对比（first）**：

| kind | shift(px) | diffusion | vqbet |
|---|---|---|---|
| goal | 12 | 0.077 | 0.062 |
| goal | 24 | 0.040 | 0.007 |
| goal | 48 | 0.000 | 0.000 |
| goal | 72 | — | 0.000 |
| home | 0 | — | 0.600 |
| joint | 12 | 0.098 | 0.068 |
| joint | 24 | 0.013 | 0.010 |
| joint | 48 | 0.005 | 0.000 |
| joint | 72 | — | 0.000 |
| object | 12 | 0.630 | 0.568 |
| object | 24 | 0.677 | 0.573 |
| object | 48 | 0.640 | 0.613 |
| object | 72 | 0.580 | 0.562 |

**Goal 族跟随增益**（相对原位端点基线，种子层 CI95）：

| shift(px) | gain | CI95 |
|---|---|---|
| 12 | 0.793 | [0.58, 1.01] |
| 24 | 0.599 | [0.44, 0.77] |
| 48 | 0.269 | [0.12, 0.42] |

## 4. 能说与不能说

- **能说**：① object 位移对 diffusion 几乎无损（first 0.58–0.68，接近原位 0.67，且不随幅度衰减）——与 vqbet 表现一致（0.56–0.61），两个公开权重都对 block 起始位置鲁棒；② goal/joint 位移下 diffusion 在 12px 有少量跟随成功（first 7.7%/9.8%），24px 即基本归零，48/72px 全 0 —— 略优于 vqbet 同格但同一量级；③ diffusion 的 goal 跟随增益在 12px 达 0.79（CI [0.58, 1.01]），高于 vqbet 的 0.72，但增益不等于成功 —— 端点被位移拉动却到不了新目标（other≈0.87-1.0）；④ 增益随幅度单调衰减（0.79→0.60→0.27），与 vqbet 同规律。
- **不能说**：train-time 干预是否能把"端点拉动"转化为"新目标上的成功"——这是 P4–P7 的问题，P3b 只覆盖公开权重。

## 5. 偏离与问题

- 执行平台为 Kaggle 而非 Colab（Vultr 验证阻塞期间的协调员裁定，token 事故损失 ~6h 已修复并断点续跑）。
- Drive rows 文件夹内存在首批 token 事故期间的重复上传，交付时按文件名去重取最早版本；40/40 格齐全。
- 无 CU 消耗（Kaggle 免费额度），成本记 kaggle_gpu_hours。

## 6. 成本

| 项 | 数值 |
|---|---|
| Kaggle GPU | ~9.7 GPU·h（T4；v1 6.3h 含 token 事故损失 + v2 3.4h），上限 12 等效 |
| Vultr | $0 |
| 回合数 | 4000（40 格 × 100） |
