# 多对话交接检查与公共端接续

本目录扩展已有公共资源索引的 `handoffs`，不提供后台服务、发消息接口或第二个 writer。
`handoff_check.py` 的 CLI 只读；`apply_event()` 返回新对象，落盘仍由原公共 owner 完成。
研究 owner 保持各自 run/源码/科学账本的写权，E1只核证据，R0处理优先级和科学决定。

## 当前部署入口

公共索引当前磁盘位置（2026-10-22核查）：

```powershell
python -X utf8 -B scripts/multichat/handoff_check.py webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json
```

路径不再存在时从当前交接/公共 owner 确认位置，不能创建空索引。源包历史路径不是当前可执行路径。
现有公共接续 heartbeat 的 id 为 `automation`，目前5分钟；只读播报 id 为 `colab`，目前10分钟。
沿用已保存目标和频率，不按旧文档恢复15分钟，不创建新定时器。15/30/60分钟是无进展复查窗口。
现有 heartbeat 读取本文件，运行只读 CLI，再由公共端核证据并处理建议；输出建议并不执行动作。

## 状态、证据和允许动作

| 状态/事实 | 必要来源 | 允许动作 |
|---|---|---|
| READY | 当前授权、task/revision/input、owner及明确下一结果 | 同 owner 本轮只提供一个就绪任务；其他排队，不能直接租机 |
| SENT / ACCEPTED_NOT_ACK | 实际工具回执 | 仅表示工具接受，不能标 ACCEPTED |
| ACCEPTED | 接收者给出的范围、下一动作、交付物、真实缺口及检查点 | 登记实质接手 |
| WORKING | 具体 worker 身份/创建时间或新增工件里程碑 | 核原 worker，进度汇报/检查不刷新实质进度时钟 |
| DELIVERED | 身份对应的实际工件/原件 SHA；有期限时核有效期 | 工件已核可直接交消费者，不等口头ACK；过期输入重新交付 |
| CONSUMED | 消费者实际提交回执及当前 delivery_key | 去重，之后可 CLOSED；消息成功/建议已记不能冒充消费 |
| CLOSED / PAUSED_BY_USER | 关闭原件 / 直接用户暂停指令 | 不重新发车、不自动重开 |
| BLOCKED_EXTERNAL | 具体外部输入、blocked_reason、resume_trigger | 等真实事件；发送未知不触发空唤醒 |
| UNKNOWN | 原 attempt/物理单元的未知结果 | 对账，不重放、不转写权 |
| FAILED_TRANSPORT | 工具实际失败 | 已有有效交付优先消费；否则保存精确文件，核 path/SHA/current binding 后建议受支持的恢复 |
| worker 未知/owner失联 | 最少进程/锁/endpoint原件 | 核身份，不从超时推断死亡 |
| A依赖B且B依赖A | 显式未满足依赖边 | R0给一个接口负责人/解除无效依赖，不重复唤醒双方 |

只有确知无 worker、无新增工件且完成只读检查后，才在30分钟建议一次提醒，60分钟且提醒后15分钟建议一次升级。
R0必须给继续/修订/关闭/移交的决定或带具体证据的下一检查点。超时不转移 writer。
新实质进度重新计时；无关线不进入本任务依赖。损坏单条输出 `RECOVER_RECORD`，独立有效记录仍检查；重复ID/整体损坏拒绝整个快照。

## 兼容字段

旧记录继续读，旧 delivery/recovery key算法保留；不猜 revision、owner或输入身份，不批量改历史原件。
输出保持 `doastra.handoff_review.v1` 和原 action 字段，新增 `diagnostics` / `summary`。
旧活动记录缺字段会有 `LEGACY_FIELDS_NOT_INFERRED`，由唯一公共 writer 在有新事实时逐项处理。

新记录使用 `record_version: 2`，必填：

```json
{
  "record_version": 2,
  "handoff_id": "task/r2/input-sha",
  "task_id": "task",
  "revision": "r2",
  "input_identity": "sha256:exact-input-and-source-manifest-sha",
  "owner": "exact-receiver-chat-id",
  "sender": "exact-producer-chat-id",
  "receiver": "exact-receiver-chat-id",
  "state": "READY",
  "created_at": 1792663200,
  "send_outcome": "NOT_ATTEMPTED",
  "next_action": "Produce the specified interface and result receipt",
  "next_checkpoint": 1792664100,
  "resume_trigger": "Exact bound input receipt",
  "blocked_reason": "",
  "depends_on": [],
  "consumed_delivery_keys": [],
  "consumed_recovery_keys": []
}
```

`depends_on` 仅列**尚未满足**的具体 handoff_id；公共核实际消费/原件后移除边。CLOSED本身不证明交付成功。
`next_checkpoint` 是 epoch 或外部事件等待时的 null；`review_after` 是旧兼容复查点，存在时优先。
`checked_at/reminded_at/escalated_at` 只在实际检查/提醒/升级后登记，不预填成功。
新观察 `observation.binding = binding(row)`，绑定 task/revision/input/owner；`worker_running` 为 true/false/null，
公共端必须先核准确进程/创建时间/原 run，缺证据用null。`delivery_verified` 由真实文件核验支持，
`delivery_evidence` 含精确路径/SHA；有期限填写 `delivery_expires_at`。不记录凭据内容。
`durable_delivery` 包括 path、sha256、verified和同一binding，验证的是交接文件而非口头消息。

新版本的 delivery_key 绑定整个身份和工件，不随普通进度变化；只有实际消费后才加入 consumed 列表。
旧非终态记录切v2会改变键，必须由公共核原消费回执后迁移去重键；不能直接改版本号或将旧已消费工件当新工作。

## 公共端事件更新

`apply_event(row, event)` 是可选的纯函数：只帮助唯一公共 writer 构造经过约束的新记录。
它不是消息授权/证据认证器，调用方先独立核原件、用户授权及当前观察，再在原有单writer事务中保存。
不会自动调用它，不声称历史记录已迁移。

每个 event 包含：`event_id`、`kind`、`binding(row)`、`expected_row_sha256=row_sha256(row)`、`at`、精确 `evidence`。
函数检查行hash、身份、时间顺序和状态，返回新对象，不修改输入。
完全相同事件幂等；同event_id不同内容拒绝；旧行hash拒绝。公共保存前须重新确认实际行未变。

- `SEND_RESULT`：带原工具 `reply`；失败不伪标SENT，接受只标SENT，不标ACCEPTED。
- `ACCEPT`：另带 scope、next_action、delivery、blocked_reason、next_checkpoint，保存一次实质接手。
- `PROGRESS`：另带新 progress_identity，重复里程碑拒绝，不用重复汇报重置时钟。
- `DELIVER`：公共已核精确evidence，可带delivery_expires_at；不隐式消费。
- `CONSUME`：另带当前delivery_key和消费者提交回执；成功进入CONSUMED，再用CLOSE关闭。
- `CHECK`：只记检查时间；`REMIND` / `ESCALATE` 只在建议允许且真实工具接受后记录。
- `BLOCK`：带真实blocked_reason；`PAUSE`：带直接人类指令证据/direct_user_instruction；UNKNOWN/CLOSE保存原终态证据。

保存建议的last_action_key不等于执行了外部动作。新v2交付仅以实际消费列表去重。
已发送恢复请求的恢复键也不能当作消费键；原公共heartbeat仍按支持的工具和实际结果记录。

## 验证与回滚

```powershell
python -X utf8 -B -m unittest discover -s tests -p test_multichat_handoff_check.py
python -X utf8 -B reports/workflow_optimization_20261022/verify_workflow.py
```

验证只在本任务fixture落盘，不发真实消息、不写公共索引、不建云资源。
部署仅替换当前检查脚本、引用文档和原公共heartbeat提示；已运行冻结科研源不改。
回滚前公共确认没有检查进程使用该文件，再从本报告目录 `handoff_check_before.py` 恢复脚本；
已写v2记录不得拿旧脚本读取，应保留新版或在原公共owner核证据后单独迁移。
heartbeat回滚使用本报告保存的旧prompt，经官方automation_update更新原id，不新建任务。

宿主离线、模型服务无额度/503、连接器拒绝和未知工具响应不能由本脚本修复。
它们不能证明worker停止；不自动换模型、重启应用或连续重发来掩盖故障。
本轮本地及历史证据核验不等于新版公共端在线写回实测，实际范围见本任务RESULT.md。
