# 项目运行接口与训练路径

2026-10-26组织覆盖：以下owner对应正式单对话的部门子 Agent，公共资源事务仍唯一写入。旧chat/heartbeat仅历史接口，不据此创建会话或唤醒；执行方法见[正式工作流](../../../../docs/SINGLE_CONVERSATION_WORKFLOW.md)。

所有路径相对项目根。这里是接口索引，不是实时进度表；准确版本由当前派工、原owner和实际回执确定。

## 复用的执行层

- `../doastra-research`（相对本Skill）：科研语义、数据分母、暂停恢复、验证与版本底线。
- `../doastra-colab`：有限Colab生命周期、环境复用、Drive完整提交和释放；读实际本机CLI帮助确认语法。
- `webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment`（下称D）：公共CLI/Drive模块及资源账。
- `D/drive_transport_20261021/Drive_Transport.ps1`：项目自有持久Drive API入口。`status --refresh`、`resolve`、`put/get`、namespace和access导出以实际帮助及冻结源码为准。
- `D/drive_transport_20261021/controller_access.py`：原controller安全单元中的续期/背压钩子，不是新daemon。真实私有发布/原子切换/远端SHA/provider探针由本线核验。
- 原公共`colab` heartbeat：现有周期报告与事件接续入口；不是每个聊天各建一个轮询器。实际ID和保存提示通过现有自动化工具核验。

Colab登录负责控制运行时；Drive持久OAuth负责对象访问，两者不能混称。大包在云端按确切ID读取/哈希/恢复，本地仅小代码与证据。先预存大科学包、运行时只接小bootstrap，可避免把大包塞进短CLI上传超时。refresh凭据不放VM或源包，VM只接access-only文件。软件namespace不是Google强制文件夹权限隔离。

启动前核真实来源、环境、输入与预算；每个新VM需要自身实际读写和恢复证据。观察失败不等于worker停止。有限worker应独立于聊天存活，但本机controller、Windows/WSL/网络可能仍负责续期和释放；没有实测不能称关机也自动完成。

## 每条研究线应清楚通向训练的路径

| 路线 | 从当前科学事实到训练的路径 | 不可混淆 |
|---|---|---|
| PushT主线 | 原生产读取边界资格→预登记数据采集/完整分母→合法24/96与训练统计→固定训练/评测包 | 时序fixture复现不是新数据准入，也不是学生成功 |
| B1 CubePlace | 新同平台合格数据池→数据完整性/剂量与split→固定ACT对照训练→闭环阶段结果 | 旧101与新120分来源；旧单模型1万步不是新六模型完成 |
| B2 | 对实际父数据或学生输出独立准入→阶段语义诊断→有必要时另定可达性/学习问题 | place成功不强制等于stable-lift5；专家诊断不是学生失败，不为保持聊天活跃反复租机 |
| Can | loader/环境定位→原图像/动作/时序资格→合法视觉数据转换与recipe→训练/闭环 | math或MAKE/CLOSE通过不是完整C1动作资格 |
| SmolVLA | 正确预训练/数据处理→配置及完整processor恢复→有限GPU更新与完整恢复→注册小训练门→有条件扩大 | 已过batch不因后续config reload失败改成未过；工程更新不当正式学习结果 |

具体数量和阈值取当前合同，不把表中阶段当自动新增实验权限。主调度已在持续授权内派定后，原owner自主走完该包。一般修复在本线内完成；需要改变研究假设/指标/数据使用或突破消费预算，才升级决定。

## 本项目已暴露的几个验收要点

- 冻结状态跨lease传递使用原字节；prepare不得重新格式化JSON却沿用旧byte SHA。验收穿过真实打包/解包路径。
- tar不保留未收录空目录；receiver首次写账本前创建自己合同要求的输出目录，不通过删旧锁解决。
- 费用用官方原始精度，消费上限与并发策略分离。旧总stage费用/失败lease不能因换VM或版本清零。
- 诊断逐项在断言前保存shape/dtype/finite，避免组合断言只留一个无解释FAIL。真实空日志与未观察/丢失日志区分。
- 配置通过实际库的注册加载入口复读，完整processor包括normalizer/unnormalizer状态；保存几个JSON不等于可恢复训练。
- 科学child的正常退出、controller退出和provider COMMITTED分别留证；启动前stdout也要持久化，避免恰好在记录器创建前丢故障。

这些是已观察问题对应的检查，不要求每个新文档任务重跑一整套矩阵。相关源码/输入未变的资格直接复用；新增真实缺口才新增最小验证。
