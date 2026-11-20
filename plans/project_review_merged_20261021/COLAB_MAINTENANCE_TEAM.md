# Colab 四对话维护分工

用户明确要求新增三个维护对话，与既有公共端共同维护。新增三个均为 `gpt-6.1-sol`、推理强度 `high`。本分工提供并行实施能力，不新建调度框架、定时任务或竞争的资源账。

| 角色 / 对话 | ID | 独占责任与写入 |
|---|---|---|
| 原公共端：资源准入与总账 | 01a158e1-23f9-7570-80d0-b95fceef8c86 | 当前资源索引、准确票、账户事实、原colab heartbeat、公共版本最终集成；已在写的旧公共源码明确交接前仍独占 |
| L：Colab维护｜实例生命周期与恢复 | 01a15f13-e8b3-7af2-b16a-f39c20c255e8 | scripts/colab_maintenance_20261021/runtime/ 与对应reports/runtime/：durableUUID/完整返回、进程身份、同UUID对账、保存释放原语 |
| S：Colab维护｜存储认证与资产传输 | 01a15f13-f79c-7e02-9bcf-6468db3dc782 | scripts/colab_maintenance_20261021/storage/ 与对应reports/storage/：namespace、access-only接口、资产refs/传输/路径依赖；旧凭据和namespace等待明确移交，不复制秘密 |
| E：Colab维护｜执行包与环境接入 | 01a15f14-0504-7290-aa55-b08f1e783882 | scripts/colab_maintenance_20261021/execution/ 与对应reports/execution/：PUBLIC-MIN-CASE-ADAPTER，先ACT-TIME准确case，再MX复用 |

上表对应report完整前缀均为 `reports/colab_maintenance_20261021/`。各新owner只写自身新目录，其他代码只读；改旧共享文件前原writer必须一次给出精确路径/hash/未完成事项并停止该处写入。普通小接口交付不增加R0审批层。

## 立即工作与衔接

- 原公共端继续给已完整ready的B1、Smol、主线准入，不等待新维护团队重构。B1已有b1 namespace和独立驱动，不受ACT通用接口阻塞。
- E接PUBLIC-MIN-CASE-ADAPTER未完成任务。ACT-TIME immutable case已具备，先参数化现有目录/owner/contract/argv/env/namespace接入，交一个实际可执行绑定；不要等L/S都造新模块。
- S从公共端接正在收口的ACT-TIME/MX/π0 namespace版本，先交合法asset与storage binding；不得热改正在使用的779/943旧冻结源。
- L复用已验durableUUID/SDK返回/guard/释放代码，提供最小稳定接口及已知失败边界。实际VM的科学控制权仍归原研究owner；L不凭库存认领或停止实例。
- E组合明确版本的L/S接口或现成已验实现，研究owner提供不可变child与科学合同，原公共端签准确票，研究owner执行。未改部分不重复测试。

公共资源票、master credential写入和短分配事务只有一个明确writer；各模块代码、干净包检查可并行。接口不明只交精确缺失字段，不能循环空ACK，也不把所有模块完成当各研究线的共同前置。

## 不互相影响的约束

1. 不切共享HEAD/index，不覆盖别人脏文件；各任务精确私有备份。
2. 不热改活动冻结源码/环境/实验状态；新版本先小验证，consumer显式绑定。
3. 不移动、归档或重命名活动公共D目录；曾发生两次移动导致运行入口失效。
4. 不新建daemon/observer/heartbeat，原公共15分钟任务继续唯一维护自动报告。
5. 不代研究owner改变loss、阈值、种子、真实输入、微批累计或模型身份。
6. 最新NO_USER_CAP/各ready并行有效；真实provider限制、凭据有效性和故障保存释放仍正确处理，未知CPU不得猜停。

完成标准是具体接口能让原研究包执行并产生真实结果。代码准备、本地fixture、实际云资格、模型更新和科研成功分别报告，维护人数增加本身不是研究进展。

## E-WIN-B1-CONSUMER-01 明确新实施范围（2026-10-22）

R0已将E对此任务的权限从只读分析改为独立新scope实现：仅B1现有cloud_job/min_loop原字节，控制侧全Windows同OS；本地生产配置/ACL/文件/进程/身份到HTTP/WebSocket外部边界，0真实VM/assign/exec/stop。不构通用平台、不改全局网络，不修改旧04c175冻结源或消费3ff旧票。L提供Windows账户/runtime/身份原语，S提供正式移交的Drive接口，E唯一写consumer，B1唯一科学owner。明确处理SIGALRM/proc/killpg/fcntl差异，不能假Windows和Linux锁互通；公共负责可验证的短分配事务。完整新包/验证后再新准确合同及票，实际云资格仍待执行。WSL进程级网络诊断与此并行，谁先给可用完整通路就接任务，不要求等待所有维护模块。
