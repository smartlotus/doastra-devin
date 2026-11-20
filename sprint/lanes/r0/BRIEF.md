# R0 任务书：环境侦察（只读）

交给已有的 R0 云端对话。目的只有一个：让三条执行线不必各自摸索环境。全程只读，不申请 GPU，不改任何运行状态。限时 45 分钟，查不到的写 `UNKNOWN` 和原因。

分支 `sprint/r0`，把答案写到 `sprint/lanes/r0/reports/recon.md`，开 PR 后停下。

## 要回答的问题

**Q1 Colab 现状。** `colab usage` 的余额；`colab sessions` 是否有活动运行时；可选的 GPU 型号与各自每小时消耗。新开的云端对话能否直接使用 Colab 命令行（凭据通过哪个密钥提供、需要执行什么登录步骤）？给出一条可在新对话里照抄的最短命令序列。

**Q2 其他使用者。** Windows 上原 B 线负责人或其他对话是否仍在使用或预约 Colab、Kaggle、Drive？`devin/SCHEDULE_GATE.json` 的状态。有没有任何自动化会在未来两周消耗额度？

**Q3 SO100 PushT 原生环境。** 在 Colab（Linux）上跑原生 SO100 PushT 回合的最近一次成功运行是哪次？给出：入口脚本路径、恢复环境所用的归档或数据集标识、lerobot 与 MuJoCo 版本、渲染后端（EGL 或 Mesa）、实测每个控制步耗时。能否用 `MUJOCO_GL=egl` 做 GPU 渲染？

**Q4 资产清单。** 下列对象在 Drive 或 Kaggle 上的标识、字节数，以及从 Colab 读取它们的方法：历史 ACT 权重（2026-08-27）、历史 Diffusion 权重（so100-pusht-diffusion）、G05 教师、FTE 头 6101 与 6102、仿真专家代码及其依赖、96 条示范数据集的原始数组、历史人工示范数据集 `so100-pusht`。

**Q5 环境的复位分布。** 从环境源码读出：复位时物体位姿和目标位姿各自如何采样（范围、是否固定）；T 形块的尺寸（毫米）；工作空间边界；动作的合法包络。历史人工示范数据集里目标位置是否变化过？

**Q6 旧原始数据的可达性。** 云端对话能否读取 `smartlotus/doastraforgpt` 的 `codex/recovery-plan-20261118` 分支（`runs/` 下的回合 JSON 和轨迹 NPZ）？不能的话需要用户做什么授权。

**Q7 仓库体积。** `scripts/devin/check_bundle.py` 的总量预算已在启动 PR 中调到 175 MB。确认合入后环境构建能通过，并报告当前已跟踪文件总字节数。

**Q8 公开基准依赖。** 在本对话的 VM 上安装 `gym-pusht` 和 `lerobot` 是否可行（磁盘、Python 版本）？Hugging Face 上 `lerobot/diffusion_pusht` 与 `lerobot/vqbet_pusht` 是否存在、可匿名下载？只查询元数据，不下载权重。

## 不要做的事

不启动训练、仿真或评测；不创建或停止 Colab 运行时；不重放任何旧实验；不整理或审计旧证据；不写新的检查脚本。
