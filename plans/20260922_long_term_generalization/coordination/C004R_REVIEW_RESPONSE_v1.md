# C004R/v1：核实并处理网页静态主审发现

Planner：01a1429b-873c-7e61-972b-7734d16e0808；执行Owner：01a1425a-d16e-7612-a366-4d9ce6d6d060。
用户已直接恢复科研和条件式扩数据。本包是正式运行前必要修复，不新增科学问题/数据/预算；不发C005。

主审原文webhelp/chatgpt_review/c004_lossless_storage_code_review_20261016_v1/response.md，SHAe4c337c6e0acb69a3945750ada51eb3d8aae2a8f8a387bba6c52b7387fabd371；结论REVISE。固定C004审议快照及原V2保持不变，不覆盖历史manifest/源码快照。

## F1：首次anchor发布顺序

网页指出codec.pack在第一块物理动作之后才惰性创建完整anchor，anchor写入失败将留下本可避免的未知物理工作。请以实际固定源码确认调用顺序；若成立，在现有独占启动/worker路径、任何新物理/模型工作前，完整发布并核验单一合同绑定anchor。不得换科学来源或重复创建多份anchor。

验证anchor NPZ和receipt发布各自失败：没有执行物理/forward、没有pending live；修好存储后可通过原明确入口继续初次启动且不重置科学账本。说明freeze已生成但MANIFEST未生成时的准确重入方式，不能让操作者删除合同/锁。

## F2：专家块、checkpoint和成功case的提交顺序

先补原research/privileged_native_cut/runner.py的finish_case固定源码上下文，重现网页指出的实际提交窗口。严格区分：

- 已提交单元应可恢复、不重复计费；成功case不能被下游当成完整而缺同步观测。
- 未持久化物理工作遇任意硬崩溃，现有合同允许明确UNKNOWN_WORK并拒绝重放；不能把未承诺的“任意指令处零丢失”当必须实现的新系统。
- 若新的磁盘保护/正常STOP可在已执行块与必要证据发布之间触发可恢复PAUSED，却使恢复必然卡在缺receipt，这是需要修复的真实集成问题。

依据复现将F2标FIXED或DISPROVED_WITH_EVIDENCE；若成立，用既有原子单元与有限reconciliation关闭必要窗口，优先保证RGB/物理块可恢复后再发布成功case。若原逻辑只是合约允许的保守UNKNOWN，提供测试和措辞纠正，不强行建设跨文件事务服务。

至少覆盖动作后、checkpoint后、同步块后、case发布前的中断点，以及正常空间暂停/STOP。恢复或明确UNKNOWN两类都需证据；绝不接受缺观测的成功case、免费重算或改计费。不给“任意硬crash永远无损”保证。

## 范围与交付

仅动真实受影响的本轮codec/control/expert/data/runtime/storage及测试/版本接入；不改root/seed/采样/监督曝光/成功阈值/运行帽，不重审算法方向。保留旧V2合同和快照；修复若改变源码，另生成V3准备/新快照，execution_enabled=false，逐项确认科学字段0差异。C005将绑定实际通过审议的新准备版本，不复用C003。

本包只做CPU/隔离故障夹具与必要静态检查，既有未变验证复用；不新建真实仿真或训练。实际GPU/物理验证仍随后续有限运行。

交付reports/l1_coordination_20261016/C004R_FINDING_RESPONSE.md：F1/F2处置、实际触发/反证、最小diff、测试/退出码、旧新digest和未覆盖。另给固定增量网页复查包，含改变文件、finish_case上下文、直接调用者、相关新测试/结果和原finding，不重打33文件全包。不把主审自己建议的具体函数参数当事实，必须适配真实接口。

完成后一次回报规划端路径/SHA。规划端发送一次增量网页复核并处理关键证据，之后直接决定C005。执行端独占代码、.ops/PROJECT.md、Git；规划端独占网页。精确备份本任务及本轮恢复记录/协作规范/网页原文，不并发Git。无需空ACK或人类再次许可。
