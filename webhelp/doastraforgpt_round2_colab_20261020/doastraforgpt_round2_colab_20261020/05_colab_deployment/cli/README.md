# 当前 T4 的 CLI 入口

## 当前实际任务：独立base30训练已启动

用户要求立即训练后，已另冻结 `observations/B1_STANDALONE_TRAINING_CONTRACT.json`，seed886101/原配方/目标10000更新/2400秒活动帽，run `b1_linux_base30_seed886101_20261020_v1`。它是独立base30训练，不是缺少90条数据的完整30/120六模型对照；原正式120门没有解除。原始训练worker和合同已在Drive单独只读保存。

实际独立进程PID24076已在启动CLI退出后继续训练，观察到2750/10000、2500完整checkpoint已提交Drive。该段是带时间的历史观测，实时进度以状态入口为准。

- `Monitor_Colab_B1_Training.bat`：当前训练只读TUI。
- `Status_Colab_B1_Training.bat`：核对PID/创建时间、实际进度、GPU与日志。
- `Pause_Colab_B1_Training.bat`：请求当前run安全保存并暂停。
- `Resume_Colab_B1_Training.bat`：只接受干净PAUSED的同run/完整COMMITTED回执，累计预算不重置。

不要重复点击旧资格启动入口。两次CLI预执行连接失败发生在训练代码提交前，随后仅关闭已核实的本地失败客户端，通过新Jupyter客户端会话身份连接同一内核，已成功启动；没有重启VM或热改冻结worker。当前训练完整暂停/恢复还未主动中断实测；同后端的资格检查已经通过，不能将这两种证据混为一项。

机器名称：`doastra-r2-b1-cubeplace-t4-20261020`。
显示用途：**Doastra / B1 CubePlace / T4 / 恢复资格**。
唯一端点：`gpu-t4-s-kkb-ass1a1-33vskq9dz5vln`。
当前所有者：部署对话 `01a158e1-23f9-7570-80d0-b95fceef8c86`。
它附接用户原有T4，没有新建VM。主线的CPU会话 `doastra-cli-env-20261020` 由主线对话独立控制。

这个名字是CLI的会话别名，不会修改Linux系统主机名。其他CLI配置可能将同一端点显示为`[?]`；以端点和共享归属文件辨认。
远端 `/content/doastra_round2/RUNTIME_OWNER.json`、Drive `doastra_round2/runtime_registry/<会话名>.json` 与本机 `observations/CLI_MACHINE.json` 记录相同归属。

## 当前使用

复用已安装的官方 `google-colab-cli0.7.4`、Ubuntu-24.04 WSL及已完成的Google OAuth。
本任务的认证、会话、历史和日志放在本部署目录已忽略的 `.runtime_cli/`，不修改主线CLI的会话文件。
不允许此入口创建、重启、停止VM或操作其他会话。

当前默认是先完成B1数据传输和验证，再执行固定两进程资格：base30/validation9、seed886102、合计3次工程更新、累计300秒；不是六模型正式训练。
部分上传文件保留，不当作合格输入。压缩传输必须同时通过压缩包SHA、解压后原tar SHA、manifest及所有资产SHA验证。

**2026-10-20 21:54 +08实际资格PASS**：两个ACT进程合计3工程updates/正式0，累计42.0316秒；模型/AdamW/sampler/RNG/stats/recipe全部相同。3代完整checkpoint在Drive，原始小型回执/日志已下载并通过ZIP哈希验证。入口保留供读取/接手；本固定资格已封口，不能再次点击启动或第二阶段。
证据：`../observations/B1_GPU_ACCEPTANCE_20261020.json`、`../observations/b1_cli_20261020T135741/`。

Windows入口：

- `Monitor_Colab_B1.bat`：只读连续状态；Q/Esc只关闭观察，其他按键不发送控制。
- `Status_Colab_B1.bat`：读取一次完整状态。
- `Start_Colab_B1_Qualification.bat`：明确启动stage1；已有尝试会拒绝，不重置预算。
- `Continue_Colab_B1_Stage2.bat`：只接受干净的stage1和原step1回执；FAILED/UNKNOWN/terminal不重跑。
- `Pause_Colab_B1.bat`：仅请求这个资格run暂停；已关闭时不新建STOP文件。

这些手动启动入口供接手使用。当前Agent在执行时不要重复点击。
资格中断可在固定资格run目录创建空文件STOP；worker在安全边界保存，并将该工程资格封为未完成，不冒充通过或可重新发车。

## 错误与日志

CLI直接返回远端stdout、traceback及worker退出码。另检查官方客户端这一次调用追加的error记录，防止远端报错但本地返回0的情况。
CLI观察超时不能证明远端退出：重连同一VM，先读进程、STATUS和COMMITTED回执，不重新启动。
Google OAuth/Drive授权和账户额度操作仍可能需要用户本人；没有绕过授权或会话回收限制。
环境安装成功不等于完整ACT状态恢复通过，更不等于学生学会或方法有效。
