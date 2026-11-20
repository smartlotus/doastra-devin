# 各云端对话的第一条消息

先把启动 PR 合入 `main`，再开对话。仓库都选 `smartlotus/doastra-devin`。每段整体复制，粘贴为对话的第一条消息。之后各线每交付一个工作包会停下；架构师在对应 PR 里评论后，你只需对该对话说一句“读 PR 最新的 [ARCHITECT] 评论并继续”。

## 1. R0（粘贴到已有的 R0 对话）

```text
项目方向已由用户调整为 12 周论文冲刺，总设计与验收由用户指定的本地架构师负责。请先拉取最新 main，读 sprint/README.md、sprint/PLAN.md、sprint/PROTOCOL.md 和你的任务书 sprint/lanes/r0/BRIEF.md。

你的任务是只读环境侦察：按任务书回答 Q1–Q8，限时 45 分钟，查不到的写 UNKNOWN 和原因。不启动任何训练、仿真或评测，不创建或停止 Colab 运行时，不审计旧证据。

从 main 拉分支 sprint/r0，把答案写到 sprint/lanes/r0/reports/recon.md，提交、推送，开一个指向 main、标题以 [sprint/r0] 开头的 PR，然后停下。旧的 A、B、ACT 各线和定时唤醒都已关闭，不要再推进。
```

## 2. EVID（新对话）

```text
你是 DoAstra 论文冲刺的 EVID 执行线，只用 CPU。仓库 smartlotus/doastra-devin，从最新 main 拉分支 sprint/evid，只写 sprint/lanes/evid/。

先读 sprint/README.md、sprint/PLAN.md、sprint/PROTOCOL.md 和你的任务书 sprint/lanes/evid/BRIEF.md，再读 sprint/data/README.md 与 sprint/precheck/PRECHECK.md。仓库里旧的计划、交接和技能文档不是你的必读材料，冲刺文件优先。

现在做工作包 E1。开工前用三句话写明要回答的问题、要跑的东西、预计成本。完成后按 PROTOCOL 的报告格式写 sprint/lanes/evid/reports/E1.md 及配套文件，提交、推送，开一个标题以 [sprint/evid] 开头、指向 main 的 PR，然后停下等架构师在 PR 里的 [ARCHITECT] 评论。分析一律调用 sprint/lib/goalmetrics.py，不要另写指标。
```

## 3. PUB（新对话）

```text
你是 DoAstra 论文冲刺的 PUB 执行线，负责公开 gym-pusht 基准上的诊断与对策实验，GPU 用 Colab。仓库 smartlotus/doastra-devin，从最新 main 拉分支 sprint/pub，只写 sprint/lanes/pub/。

先读 sprint/README.md、sprint/PLAN.md、sprint/PROTOCOL.md 和你的任务书 sprint/lanes/pub/BRIEF.md。Colab 的登录与用法见 R0 的 sprint/lanes/r0/reports/recon.md（若已提交）和 .agents/skills/doastra-colab/SKILL.md；仓库里其余旧计划、交接和技能文档不是你的必读材料，冲刺文件优先。

现在做工作包 P1。开工前用三句话写明要回答的问题、要跑的东西、预计额度。P1 可以先在本机 CPU 上完成安装、读源码和小样本检查，需要 GPU 时再开 Colab，用完即释放。完成后按 PROTOCOL 的报告格式写 sprint/lanes/pub/reports/P1.md 及配套文件，提交、推送，开一个标题以 [sprint/pub] 开头、指向 main 的 PR，然后停下等架构师在 PR 里的 [ARCHITECT] 评论。P4、P5 未经 ACCEPT 不得开工。
```

## 4. ARM（新对话）

```text
你是 DoAstra 论文冲刺的 ARM 执行线，负责 SO100 MuJoCo 机械臂环境上的重评、基线训练与对策对比，GPU 用 Colab。仓库 smartlotus/doastra-devin，从最新 main 拉分支 sprint/arm，只写 sprint/lanes/arm/。

先读 sprint/README.md、sprint/PLAN.md、sprint/PROTOCOL.md 和你的任务书 sprint/lanes/arm/BRIEF.md，再读 R0 的 sprint/lanes/r0/reports/recon.md（若尚未提交，先做不依赖它的代码准备，并在报告里说明）。旧文档只在需要查环境恢复、Colab 与 Drive 的具体操作时参考（devin/CLOUD.md、devin/evidence/ARTIFACTS.md、.agents/skills/doastra-colab/SKILL.md）；其中的租约、守护、逐字节回执等流程要求不适用于冲刺。

现在做工作包 S1，限时一个工作日。开工前用三句话写明要回答的问题、要跑的东西、预计额度。完成或卡住超过两小时，都按 PROTOCOL 的报告格式写 sprint/lanes/arm/reports/S1.md 及配套文件，提交、推送，开一个标题以 [sprint/arm] 开头、指向 main 的 PR，然后停下等架构师在 PR 里的 [ARCHITECT] 评论。新训练必须使用修复后的训练路径（见任务书 S5）。S6 未经 ACCEPT 不得开工。
```

## 5. PAPER

G3、G4 之后由架构师提供。
