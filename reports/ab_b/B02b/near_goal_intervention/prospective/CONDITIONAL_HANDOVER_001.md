# B 线条件性先导交接

北京时间 2026-11-20 12:32 核验。按用户要求，本对话完成收尾，由下一对话接管。Colab 第三根会话由现有控制器继续执行、归档并释放。接手后复核原端点和运行记录。

## 已验收的证据

- 原同状态对照的三组成功数为原策略 0/3、同伴动作 3/3、等幅反向 1/3。新先导沿用反向第四臂。
- 用户选择独立的条件性先导，原 v1 的物理与耗时准入结论保留。50 条 G03/G04 重建配置与 168 个封存初态完成 8,400 次比较，零碰撞。历史原始状态继续记作未知。 [先导范围](CONDITIONAL_FEASIBILITY_001.md) · [预算与队列](CONDITIONAL_PLAN_001.json)
- 八根初态各配对两个模型和四个策略，总计 64 个回合。前两根 16 个回合均已通过私有 Drive 全字节归档、逐轨迹复算及 VM 释放确认。首根第一个模型四臂均于第 78 步成功，第二个模型四臂均于第 1,000 步超时。第二根两个模型四臂分别在第 105 和 98 步成功，均早于干预时刻。当前尚无可归纳的净收益或损害结论，优化器更新为零。 [首根审计](CONDITIONAL_ROOT_01_INDEPENDENT_AUDIT.json) · [第二根审计](CONDITIONAL_ROOT_02_INDEPENDENT_AUDIT.json)

## 仍在运行的第三根

| 项目 | 已核验状态 |
|---|---|
| 本地运行目录 | `.runtime/ab_b_local_20261110/near_goal_conditional_feasibility_001/root_03` |
| 合同 SHA-256 | `3afc1f0bcb0be36316b46d5c8a9e9b8ed1da684f52643da4ffabd775738e073b` |
| Colab 绑定 | `gpu-t4-s-usw1b3-10ovlmr96rwuh`，Notebook UUID `c1571cbe-94ce-454b-9970-5584ab28f8a0` |
| 进程身份 | 云端 PID `726`，本地守护 PID `62476`，创建时间戳 `1795148773.2051659` |
| 12:32 的真实进度 | 11 组输入已恢复。仿真进度账本和回合结果尚未出现 |
| 冻结时限 | 北京时间 13:34:48 停止计算，13:38:48 租期上限，预留 240 秒归档与释放 |

第三根会话只负责当前初态。守护进程按合同持有归档与释放职责，下一对话接管观察与后续调度。读取精确会话的 `WORKER_PID.json` 和 `COLAB_CONTRACT_001.json`。云端只读目录为 `content/near_goal_conditional_feasibility_001_r03/`，回合状态读 `output/PILOT_ROOT_RESULT.json`，操作计数读 `output/LEDGER.json`。临时观察失败时继续核对同一端点，保留原工作身份。

## 接续入口

从项目根运行。12:32 已实测的本地 HTTP 代理为 `127.0.0.1:1089`。接手时复核网络与实际端点。授权资料留在本地既有私有位置。

等第三根的 `ARCHIVE_ACCEPTANCE.json` 已完成全字节验收，且 `CONTROLLER_FINAL.json` 记录 `RELEASE_CONFIRMED` 后运行：

```powershell
$env:HTTP_PROXY = 'http://127.0.0.1:1089'
$env:HTTPS_PROXY = $env:HTTP_PROXY
$env:AB_B_DRIVE_PROXY = $env:HTTP_PROXY
$env:NO_PROXY = ''
$colab = '.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/near_goal_intervention/colab'
python -B "$colab/audit_conditional_pilot.py" 3
python -B "$colab/summarize_conditional_pilot.py"
```

审计通过且当前决策允许继续时，按冻结顺序发车第四根：

```powershell
$env:NO_PROXY = 'api.kaggle.com,www.kaggle.com,storage.googleapis.com'
python -B "$colab/prepare_conditional_pilot.py" --start-root 4
```

每根先验收原归档并核实实际释放，再推进下一根。技术缺失保留在 64 个计划单元的分母中。阶段报告汇总逐种子净收益、恢复率、损害率、触发暴露、缺失边界及消耗。验证集和确认集保持封存。下一对话须先读主交接和项目科研技能，再承担单一接续职责。
