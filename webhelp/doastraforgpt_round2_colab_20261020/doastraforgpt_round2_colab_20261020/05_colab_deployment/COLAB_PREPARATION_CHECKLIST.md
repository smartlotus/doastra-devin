# 当前操作入口与验收（2026-10-20）

## 当前实际状态

**最新已交付：独立base30 ACT训练10000更新完成，最小推理包已回传，本机实际ACT加载/前向兼容性PASS，T4已释放。** 详见 `B1_TRAINING_DELIVERY.md`，固定模型在 `received_inference/b1_linux_base30_seed886101_final10000/`。训练活动993.350秒；完整胶囊在Drive，5代保留对象已重新读回校验。尚未闭环评测，学生任务成功率未测；120数据仍缺90，正式剂量比较未执行。
原T4 endpoint已于14:32:12UTC在服务端确认释放，见 `observations/CLI_T4_RELEASE.json`；不要再连接旧会话。下面部署/资格过程记录是历史步骤，当前无需重复安装、资格或重训。

**最新CLI实测：B1真实ACT完整状态恢复资格已通过。** 原T4已由本对话附接，名称 `doastra-r2-b1-cubeplace-t4-20261020`，未新建VM。两个独立ACT进程合计3次工程更新/正式0，累计42.0316秒；恢复后的model/AdamW/sampler/RNG/stats/recipe与连续更新全部一致。3代完整checkpoint保存在Drive；回执和日志已下载并验证，入口 `observations/B1_GPU_ACCEPTANCE_20261020.json`。
本固定资格已关闭，**不要再运行stage1/stage2按钮**。当前本机 `cli/Monitor_Colab_B1.bat` 和 `cli/Status_Colab_B1.bat` 可观察状态。原T4归属和用途记录在 `observations/CLI_MACHINE.json`、远端 `RUNTIME_OWNER.json` 和Drive `runtime_registry/`。主线CPU会话按其结果已经恢复环境并释放，本对话不控制其他CPU会话。
现在的下一步是推理结果导出/本地导入；B1扩量90条、主线新96数据、Can专用后端、完整正式预算仍未齐备。

**最新：用户回传的两份完整环境结果已通过。** T4实际CUDA矩阵乘/卷积、ACT导入和316份LeRobot源码核验成功，隔离环境为Torch2.10.0+cu128/vision0.25.0+cu128；Drive环境归档已提交并读回校验。结果索引是 `observations/ENVIRONMENT_ACCEPTANCE_20261020.json`。
这两份环境回执生成时ACT优化器更新0；其后的3次B1工程更新见上面的CLI结果。下面的系统环境版本是安装前的历史预检。

已收到用户实测 runtime_preflight JSON：Linux x86_64 / glibc2.39、Python3.13.15、Tesla T4 15360MiB、驱动580.82.07、Torch2.11.0+cu130、vision0.26.0+cu130、CUDA可见；RAM总12.67GiB、可用11.44GiB，本地磁盘可用193.31GiB。LeRobot未安装。

用户截图显示当时可用200CU、当时面板约0.08CU/h；截图是在切换GPU的界面，不能把该速率视作T4速率，也不是当前实时余额。Drive实际余量、T4实时CU/h、ACT真实秒/update均尚未测得。

本机工程测试不等于实际云端结果；现在已有B1限定GPU资格和独立base30实际训练证据。**完整30/120六模型正式对照未跑，独立base30训练1模型/10000更新已完成，暂无本对话活动云VM或worker。**

## 现在只做环境安装

当前T4已经安装成功，**不再运行安装/恢复脚本**。B1真实数据资格也已通过，下一步做结果回传链；主线CLI的CPU环境恢复按其结果已经通过并释放。

### 当前已有下载目录的恢复

以下为本次已完成修复的重入说明，仅在同类未完成attempt需要恢复时使用。当前用户的 `env_attempt_01` 已验收通过。
已复现并修复 `setuptools80.10.2` 内置12份vendor metadata导致旧冻结器误判的错误。
保留当前VM和目录，上传本目录 `COLAB_ENV_RESUME_V2.py`，新增代码单元运行：

```python
%run /content/COLAB_ENV_RESUME_V2.py
```

V2复用已有wheels进行hash冻结、离线安装和验收；不重新解析下载，不删除同名目录。
成功交回 `ENVIRONMENT_RESULT.json`；失败交回新诊断ZIP（包含 `RECOVERY_FAILURE.json` 和完整异常）。
旧诊断ZIP只有两份下载/引导日志，不能凭它确认云端已修复。
下面首次部署步骤仅适用于没有现存attempt的新VM，不要在当前失败目录上重复执行build。

### 首次部署

1. 上传同目录 `COLAB_ENV_SETUP.ipynb` 到Colab。
2. 第一次保持MODE=build、ATTEMPT=env_attempt_01。CPU可以构建环境；T4可以安装后直接验CUDA，但整个占用期间可能消耗更多CU。
3. 全部运行；出现文件选择框时，上传 `ready_to_upload` 中由 `ENVIRONMENT_PAYLOAD.json.archive` 指定的那个 `round2_environment_*.tar`（约1.2MB）。Notebook已固定相同SHA，不要任选旧归档。
4. 手动授权自己的Drive，程序输出到 `MyDrive/doastra_round2/environment`。
5. 安装到本次attempt下的隔离venv。目标Torch2.10.0+cu128 / vision0.25.0+cu128，使用本机真实LeRobot0.4.4源码（316个Python文件），原许可证随源码wheel保留。不修改原Windows环境。
6. Linux依赖先解析/构建wheel，再对每个wheel固定版本和SHA；只从本地wheelhouse离线安装，运行pip check、实际ACT导入与源码hash核验。在线解析/构建阶段不是已经锁定的环境，只有成功生成完整wheelhouse后才可称已冻结。
7. GPU存在时运行真实CUDA矩阵乘和卷积；这仍不是ACT训练/恢复资格。Notebook会下载 `ENVIRONMENT_RESULT.json`，把它交回当前会话。
8. 确认Drive中有环境tar和对应COMMITTED回执后，可断开并删除运行时释放资源。临时venv随VM删除；下一台VM用MODE=restore、填写归档完整路径和SHA，重新离线安装。

失败时保留日志。新环境不会自动重试。下载/构建单阶段上限1800秒、安装900秒、导入/内核检查120秒，磁盘保留至少8GiB；实际依赖能否在此CPython3.13平台全部构建，尚待这次真实执行证明。

## 按哪份计划推进

本次部署依据用户指定的 `doastraforgpt_round2_colab_20261020` 第二轮计划包；它是新的准备/实施任务。不会把原Windows封口路线重命名后再跑，也不接管原其他会话的实验控制。

| 线路 | 第二轮正式训练目标 | 前提与当前实现 |
|---|---|---|
| PushT | 24/96独立示范 × 3seed = 6 ACT；各final5000 | 新便携后端已写入、仅本机工程验证；96合格示范未齐，不允许旧FTE/旧NPZ替代 |
| CubePlace | 30/120 × 3seed = 6 ACT；各final10000 | 独立adapter、导出链和worker已有本机工程证据；90条扩量缺失，真实GPU恢复资格未跑 |
| CubeLift | 复用CubePlace父轨迹阶段指标 | 不增设独立六模型训练，不把相同父轨迹当独立复制 |
| Can | 45/180 PH × 默认3seed = 6模型 | 环境/图像/动作时序资格尚缺；具体更新、batch、模型/horizon未冻结，不能填成PushT配方 |

主要把离线GPU训练放在Colab；文件整理/源端审计在本机CPU，CubePlace采集和闭环评测按其计划留在本机。Can的Linux原生资格若有必要另冻结范围；不是把所有任务搬到Colab。各线达到数据/平台条件后串行进入GPU队列。

## 训练单元如何使用

`COLAB_TRAINING_UNITS.ipynb` 默认prepare/不工作。先安装上述环境，再由实施AI制作并校验正式输入包。

CubePlace另用 `COLAB_B1_QUALIFICATION.ipynb`，配套固定 `exports/b1_base30_qualification_v2.tar`（345047040字节）。
它只含30条train、9条validation及合法输入/来源链，不含test数组；不是完整120正式训练包。
默认prepare不构建模型；启用后先 `qualify-start`，成功后同一run `qualify-resume`，两独立进程合计3次工程更新、累计300秒上限。
只有实际生成 `QUALIFICATION.json` 且PASS才证明当前平台完整状态恢复；当前没有这个云端结果。
不要用当前源码覆盖v2包内helper：v2是不可变快照，V2环境恢复脚本在包外修复安装。

新PushT后端保留当前主线：双RGB224、5关节、H16预测/H6执行、一次train-only规范化、AdamW双参数组、4×4梯度累计、condition→episode→anchor三个独立RNG、共享base24统计、固定final5000。输入图像按NPY mmap惰性读取，terminal observation不能当动作anchor。

命令（在正式bundle根目录；不能使用本模板直接发车）：

```text
python -B -m portable_unit.bundle --draft <冻结白名单合同> --output <新的导出目录>
python -B -m portable_unit.verify_bundle --root <导出根>
python -B -m portable_unit.train_worker --root <根> --run <Drive资格run> --mode qualify-start
python -B -m portable_unit.train_worker --root <根> --run <同一个资格run> --mode qualify-resume --checkpoint <split_step1.COMMITTED.json>
python -B -m portable_unit.train_worker --root <根> --run <新正式run> --mode train --model-id <冻结模型ID> --qualification <真实资格JSON>
python -B -m portable_unit.train_worker --root <根> --run <干净暂停run> --mode resume --model-id <同模型ID> --checkpoint <完整COMMITTED.json> --qualification <真实资格JSON>
```

ENVIRONMENT_WORK要对应环境Notebook的实际ATTEMPT。输入包须包括真实训练数据、统计/来源收据、模型config、离线backbone、完整代码、环境锁和wheelhouse；环境源码包不是正式训练输入包。

`ROUND2_COLAB_MANIFEST_TEMPLATE.json` 为DRAFT，缺少数据、种子、预算，不能运行。当前主线原始11条合格新示范没有被拼接成96，也没有重新采集。CubePlace/Can绝不能进入PushT后端；它们的动作维度、相机、模型与状态语义不同。

## 分层验收

1. **环境层**：环境版本、完整LeRobot源码hash、pip check、ACT实际导入；T4真实CUDA矩阵/卷积通过。环境结果中optimizer_updates必须为0。
2. **真实训练/恢复层**：使用实际数据，进程一连续2步并保存step1/step2；退出后进程二从Drive恢复step1再做1步，逐项比较model/AdamW/scheduler/sampler/RNG和指标。总3次工程更新，0正式更新。模型、数据、平台变更会失效，不宣称跨平台bitwise恢复。
3. **正式结果层**：固定六模型、最终更新、全体失败/未知/未运行、样本曝光、日志和累计预算。每代完整状态先本地序列化回读，再复制Drive，读回大小/SHA后写COMMITTED。新正式run最多保留最近两代及step0/final5000；退役前先验证新对象，不清理旧研究。
4. **学习与科学层**：回传与兼容校验、冻结新roots上的闭环评测、每seed和配对区间。离线loss、环境PASS、训练结束均不是学生学会的证据。

当前缺项：云端实际安装与GPU检查、实际数据恢复资格、96/120完整训练输入、B1/Can专用后端、实际CU预算冻结、推理导出/校验导入和后续评测。不能称第二轮所有训练部署完成。

## 暂停、异常与资源释放

- 活动worker逐步输出进度；STATUS/CLI status只读。
- 在Drive的本次results/RUN_ID目录放入名为STOP的空文件，下一optimizer边界保存并报告PAUSED。
- 干净PAUSED显式resume验证完整状态后，只清除该run的STOP。VM失联/OWNER未释放/FAILED/UNKNOWN不自动重试、不手删锁；累计未观测耗时需要先核对。
- 关闭浏览器不保证VM立刻释放。无任务时菜单“运行时/代码执行程序 → 断开连接并删除运行时”；先保存Drive产物，再释放临时盘。
- CU消耗与已分配运行时有关，闲置也可能扣CU；以当下资源面板速率/余额为准。本程序不读账号账单，不自动购买额度。

官方依据：[Colab FAQ](https://research.google.com/colaboratory/faq.html)、[官方Colab CLI的资源释放说明](https://github.com/googlecolab/google-colab-cli/blob/main/skills/colab-operator/SKILL.md)、[LeRobot0.4.4依赖](https://github.com/huggingface/lerobot/blob/v0.4.4/pyproject.toml)、[Torch CUDA12.8 CPython3.13 wheels](https://download.pytorch.org/whl/cu128/torch/)。

