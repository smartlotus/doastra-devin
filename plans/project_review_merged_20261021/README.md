# 两份审查的合并执行方案

版本：MERGED_REVIEW_R1，2026-10-21。适用项目：doastraforgpt。

用户要求读取两份 AI 方案，取长补短，结合实际进度执行并继续分发任务。本合集是 R0 对这些建议的采纳决定，既不声称原审查已经实现，也不重写已冻结的实验。

1. [合并方案](EXECUTION_PLAN.md)：研究问题、顺序、资源、结果与接续。
2. [采纳与分歧处理](ADOPTION.md)：两方案的优点、遗漏、冲突和修订理由。
3. [各对话工作包](TASKS.md)：独占职责、立即动作、后继条件、退出与交付。
4. `SOURCE_MANIFEST.json`：两份输入包的本地逐文件身份；原包不修改。

当前唯一派工入口仍是 [CURRENT_DISPATCH](../project_realignment_20261021/CURRENT_DISPATCH.md)，它指向本合集；运行状态仍由原 owner 的合同、原始结果和 provider 回执确定。协作遵循 [doastra-multichat](../../.agents/skills/doastra-multichat/SKILL.md)。本目录不是第二套运行数据库。

已决定：优先闭合可训练数据和一个完整 ACT 剂量比较；Smol G1、B1 续采、主线 M2、Can C4 独立推进；B2 消费真实父工件；论文证据整理不等训练。ACT 时序、真正 MIX 训练、共同数据 Smol 和 π0 纳入后续明确工作包，按依赖接续，不扩成所有因素的笛卡尔积。

未宣称：正式新训练已经完成、π0 已接入、MIX 已有收益、Skill 能保证电脑关机后的自动执行。网页工作流仍暂停；只读取这两份已下载材料，不恢复网页审议。

最新维护分工：[Colab四对话维护团队](COLAB_MAINTENANCE_TEAM.md)，新三个对话均gpt-6.1-sol/high；不改变原研究owner与单run写入权。

跨对话不回复处理已接原15分钟协调任务：见项目Skill的[交接闭环](../../.agents/skills/doastra-multichat/references/coordination.md)。现有公共索引handoffs记录接手/交付/单次提醒/升级；脚本只读建议，不抢运行权或创建新任务系统。
