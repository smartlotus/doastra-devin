# 协调员手册（R0 云端对话执行）

用户于 2026-11-20 明确要求：冲刺要自动持续推进，直到形成完整交付或需要人工介入。架构是三层：

```
架构师（本地对话，按需）──评论控制 PR──▶ 协调员 R0 ──消息 / PR 评论──▶ EVID、PUB、ARM 三个执行对话
        ▲                                   │
        └────────── 升级事项（Issue） ◀──────┘
```

例行验收只有一条命令：`python3 -B sprint/tools/coordinate.py --pr <PR号>`。它在 `main` 的检出里运行，只读交付内容、不运行它，然后完成评论、合入、派发本线的下一个包、记账、开人工事项，并把 `state.json` 与 `STATUS.md` 提交到 `main`。同一个提交不会被重复裁决。

谁来运行这条命令：
- **GitHub Actions 工作流**（模板在 `sprint/tools/sprint-coordinator.workflow.yml`）。装好后，任何标题以 `[sprint/<线>] <包号>` 开头的 PR 一打开或一有新推送就自动运行。安装需要仓库所有者授权一次（见未结的人工事项）；装好之前这条路不存在。
- **R0**。每次醒来，对每个还没有针对当前提交的 `[COORDINATOR]` 评论的冲刺 PR 运行它。
- **架构师**，在两者都没反应时兜底。

`state.json` 只由这条命令写入。R0 只可以改其中的 `sessions`、`pending_dispatch` 和 `colab.balance_last`。

除此之外 **R0 负责命令做不了的事**：建立和更换执行对话、把跨线派发送达、跟进人工事项。

- **架构师**拥有计划、任务书、`sprint/pipeline.json`、`sprint/lib`、`sprint/tools`、工作流，处理升级事项，抽查已验收的包。
- **协调员**按本手册循环：验收、合入、派发、记账、升级。协调员不做科研判断，不改门槛，不改计划。
- **执行对话**只做任务书里的工作包。

这份授权覆盖：协调员保持自身的定时唤醒、向三个执行对话发消息、合入通过验收的 PR、直接向 `main` 提交 `sprint/state.json` 与 `sprint/STATUS.md`。除此之外不新增自动化。

## 启动（只做一次）

1. 拉取最新 `main`。原 ACT 对话已在做 EVID，继续用它。PUB 和 ARM 要写环境、跑 Colab，需要完整能力的对话：你能新开就各新开一个普通模式的对话，把 [启动消息](FIRST_MESSAGES.md) 的对应段落作为第一条消息；不能新开就升级请用户开。把三个会话链接登记到 `sprint/state.json`。通知原 A、B 对话停止旧的审计工作，不再给它们派活。
2. 建分支 `sprint/control`，只放一个文件 `sprint/lanes/r0/CONTROL.md`（一句话说明用途），开一个**不合入**的草稿 PR，标题 `[sprint/control] coordinator thread`。它是唤醒协调员的固定入口：执行线交付后在这里评论，架构师和用户也在这里发指令。
3. 唤醒以事件为主：控制 PR 上的新评论、执行对话的回复通知。另设一个兜底自检，仅在有包处于进行中时每 4 小时一次；没有进行中的包、或所有未完成的包都在等人工时，停掉自检，等评论唤醒。不要用更密的轮询。
4. 向三个执行对话说明：协议已更新，重读 `sprint/PROTOCOL.md`，交付后到控制 PR 评论。

## R0 每次醒来做什么

1. 读 `main` 上的 `sprint/state.json`。`pending_dispatch` 里的每一项是工作流已经决定、但可能还没送达的跨线派发：给对应执行对话发消息“做工作包 X，任务书见其线的 BRIEF.md，先合并最新 `main`”，送达后从 `pending_dispatch` 删掉该项并提交。
2. 对每个未合入、标题以 `[sprint/` 开头、且当前提交还没有 `[COORDINATOR]` 评论的 PR，运行 `python3 -B sprint/tools/coordinate.py --pr <PR号>`。命令报错时才用下面的手动循环裁决这一个 PR，并在控制 PR 报告。
3. 用 `colab usage` 读一次余额，写入 `state.json` 的 `colab.balance_last`。
4. 检查未结的 `[needs-human]` 事项：有了答复就执行答复、解除对应的 `blocked`；没有答复就不动。
5. 某执行对话 6 小时没有任何提交，且 `in_flight` 里有它的包：发消息询问，1 小时后仍无响应就升级。

## 手动循环（仅在 `coordinate.py` 报错时使用）

所有判断用 `main` 上的工具，在一份干净的 `origin/main` 检出里运行，绝不运行执行线分支里的代码。

```bash
git fetch origin main 'refs/heads/sprint/*:refs/remotes/origin/sprint/*'
gh pr list --state open --json number,title,headRefName
```

对每个标题以 `[sprint/<线>]` 开头、尚未裁决的 PR（包号取标题里的 `E2`、`P3` 之类）：

```bash
gh pr diff <PR号> --name-only > /tmp/changed.txt
python3 -B sprint/tools/accept.py --package <包号> --head origin/<该PR的分支> --changed-files /tmp/changed.txt
```

没有 `gh` 时，用你自己的 PR 工具取得同样的信息：未合入的 PR 列表、PR 的分支名、PR 改动的文件清单（每行一个路径）。

| 结果 | 协调员的动作 |
|---|---|
| `ACCEPT`（退出码 0） | 先算出该对话的下一个工作包（见下文派发），在 PR 评论 `[COORDINATOR] ACCEPT`、工具输出和“下一个工作包：X”（没有就写“暂无，等待派发”）；然后合入 PR（保留合并提交）；把包号记入 `state.json` 的 `accepted`，累加额度。先评论后合入，因为评论会唤醒开这个 PR 的对话 |
| `REVISE`（退出码 10） | 在 PR 评论 `[COORDINATOR] REVISE` 并贴未通过的检查项；通知该执行对话。同一个包第三次 `REVISE` 改为升级 |
| `ESCALATE`（退出码 20） | 不合入。记入 `state.json` 的 `blocked`，按下文升级。其他线照常推进 |

然后派发：

```bash
python3 -B sprint/tools/next.py --accepted <已验收,逗号分隔> --in-flight <进行中> --blocked <受阻>
```

- `ready` 里的每个包，通知其 `executor` 对应的执行对话：“做工作包 X，任务书见 `sprint/lanes/<线>/BRIEF.md`，先把最新 `main` 合并进你的分支。”记入 `in_flight`。通知方式：该对话刚被验收的 PR 上的 `ACCEPT` 评论里已写明的，不必重复；否则直接给该对话发消息；发不出去就升级请用户转达。
- `done` 为真：冲刺完成，按“完成”一节收尾。
- `stalled` 为真：没有可做的包也没有进行中的包，升级。

最后把 `sprint/state.json` 和重新生成的 `sprint/STATUS.md`（各包状态、各线已用额度、未结升级事项）直接提交到 `main`。

## 必须升级的情况

开一个 Issue，标题 `[needs-human] <一句话>`，指派给仓库所有者，正文写：发生了什么、证据链接、可选方案及各自后果、协调员建议。同时在控制 PR 评论 `[ESCALATION] #<Issue号>`，并在自己的对话里告知用户。升级后不要自己替用户或架构师做决定。

- 工具返回 `ESCALATE`：判定门未通过（G1、G2 等），或单包额度超上限。
- 同一个包三次 `REVISE`，或某执行对话报告工程问题卡住超过两小时。
- Colab 余额低于 `pipeline.json` 的 `colab_reserve_units`，或某线累计超过其上限。
- 需要凭据、付费、实机操作、对外发布或投稿。
- 执行对话 6 小时没有任何提交或回复，且发消息后 1 小时仍无响应。
- 发现执行线改动了自己目录以外的文件、改了门槛或工具。
- `next.py` 报告 `stalled`。

带 `[ARCHITECT]` 或用户的评论解除升级后，把包从 `blocked` 移回，继续循环。

## 完成

`next.py` 返回 `done` 时：确认 `sprint/lanes/paper/` 下有稿件 PDF、源文件、图表重建脚本和复现说明；在 `STATUS.md` 顶部写“交付完成”；开一个 `[needs-human] 冲刺交付完成，等待作者信息与投稿决定` 的 Issue，列出交付物路径、三个判定门的结果、累计额度；停止定时唤醒。投稿、作者信息、实机验收由用户决定。

## state.json 字段

```json
{"schema": "sprint-state-v1", "updated_utc": "", "sessions": {"evid": "", "pub": "", "arm": ""},
 "accepted": [], "in_flight": {}, "blocked": {}, "revise_counts": {},
 "colab": {"balance_last": null, "used": {"pub": 0, "arm": 0}}, "escalations": []}
```
