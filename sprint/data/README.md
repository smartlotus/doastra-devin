# 历史权重回合记录（压缩包）

`historical_checkpoint_episodes.jsonl.gz`：4,580 行，每行一个回合，711,776 字节，SHA-256 `e2fe0ecbe5e9ada1c18cf202bb28324e59d5b5ae7eeda3870178b6f50dde0b80`。

来源：私有仓库 `smartlotus/doastraforgpt`，分支 `codex/recovery-plan-20261118`，提交 `74363c3e2e69ff2e43dbcb2d9aa88a88f5adf4b0`。架构师于 2026-11-20 从下列目录的原始回合 JSON 逐文件读取并打包，未改动数值，只保留分析所需字段。

| stage | 原始目录 | 行数 | 策略 |
|---|---|---:|---|
| baseline | `runs/campaign_20260906_133552_3b44e6f2/baseline/episodes` | 240 | act_a0、act_step1、act_a2、diffusion |
| scan | `runs/campaign_20260906_133552_3b44e6f2/scan/episodes` | 1,520 | act_a2、diffusion |
| mechanism | `runs/campaign_20260906_133552_3b44e6f2/mechanism/episodes` | 520 | act_a0、act_step1 |
| confirmation | `runs/campaign_20260906_133552_3b44e6f2/confirmation/episodes` | 1,400 | act_a2、diffusion |
| local_confirmation | `runs/student_campaign_20260910_095428_89133ce2/local_confirmation/episodes` | 900 | act_a0、act_a2、diffusion |

字段：`stage, key, variant, condition, kind, delta, seed, repeat, success, initial_success, valid, timeout, steps, final_dxy, final_dx, final_dy, final_yaw_error_deg, coverage, wall_s, trace_sha256`。

- 长度单位为米，角度为度。`delta` 是该条件的平移量；`kind` 为 `home`、`object`、`target`（仅目标）或 `joint`（物体与目标同移）。
- `final_dx/final_dy` 是最后一个控制步时积木相对本回合目标的偏差。成功回合在首次达标时终止，失败回合在第 1,000 步终止。
- `valid=false` 表示复位时已达标，不计入分母。
- 两个策略是训练来源未统一的历史权重，不是本冲刺新训练的模型。
- 逐步轨迹（NPZ）不在包内，仍在原仓库同名 `traces` 目录。

这是只读证据。任何一线都不要改写或重新打包它；需要更多旧数据时在 PR 里向架构师提出。
