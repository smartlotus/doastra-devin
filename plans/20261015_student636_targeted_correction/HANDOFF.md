# L1下一项：定点纠正学习，尚未发车

**最新备份更正：** 私有任务分支远端已核对为`13a3676c442c6067da62d10fd8f2b60d97e64302`，包含下方ac96191e及本设计/原始输入审计/完整网页答复。此前EOF待同步记录为历史情况，原始失败receipt保留；当前成功receipt为`.runtime/student636_targeted_design_backup_20261015.json`。实际checkout HEAD/index均未变。此更正是成功备份后的交接补充。

用户已明确当前主要精力转向L1新方法探索，阶段性论文不再循环润色。本项是纠正动作可学习性的开发探针，尚非新算法或泛化证明。

前序教师接管已完成并审计，两条student636各66控制成功；不要重复。网页决策`student636_teacher_result_decision_20261015_v1`已capture、本地LOCAL_REVIEW已核验，13输入无漂移。接受只教两个实际学生636首窗口H6、保留旧coupled48槽、替换dense8槽的干预，不重复冻结forward诊断。

已完成：

- L1_TARGETED_STUDENT636_CORRECTION_PROPOSAL.md：问题、矩阵、停止规则、已知状态边界、未冻结资源上限。
- POINT_LABEL_MANIFEST.json：两原始查询RGB/joints/native与12个真实执行动作，原训练minmax归一化，无新encoder前向。
- CONTROL_REUSE_AUDIT.json：CPU加载已知checkpoint作元数据检查，实际N30 optimizer3600、原control3800，200更新五条sampler状态重放完全匹配；训练依赖源SHA一致。
- CONTROL_REUSE_CACHE_BINDINGS.json：29项必要旧缓存/归一化身份核对。可在保留原算法/完整draw等条件下复用两旧control3800，省去400次重复训练。没有新模型构造、forward、训练或仿真。

CPU复核来源随本目录保存为audit_control_reuse.py、prepare_point_inputs.py。它们只核验保存数据；已有输出使用独占写入保留。前者读取项目已知checkpoint的CPU元数据并重放NumPy采样，不构造策略或执行forward；不是实际训练器。

尚未实现：新point冻结特征缓存、独立第六RNG、[184:192]八槽干预训练器、两B636/一旧870的四模型评价适配、预算/暂停恢复/监控/BAT入口和正式可发车合同。不要把数据准备视为发车就绪，不应先问发车许可而把半成品交给用户。

下一步按最小代码实现而非新框架推进：复用旧384-context组装的五条完整draw、原loss/mask/optimizer/checkpoint；增加两个point均衡shuffle的独立流，完整保存其恢复身份；新候选各200固定更新，复用两个control。沿用NVIDIA CUDA:0，模型和渲染串行。所有正式新forward、训练或仿真仍需新明确发车范围，旧教师预算不可转用。

两B状态是已参与训练且来自N33后代的相关状态，从原保存动作前缀强制重建再续行，非新起点从reset全程自主。旧control cut600失败不能充作新636对照结果。按提案准备12项新同native开发评价，不打开独立池、不添加teacher action query或reset ID；一项旧870保留不表示所有旧技能无损。

当前实际Git checkout仍codex/n20-repair-20261012 / a65a1e3；大量无关工作区改动保留。前序结果本地备份提交ac96191e在任务分支codex/paper-editorial-20261015，GitHub TLS EOF导致远端当前SHA未知。不得force-push或替换远端。检查本机.runtime/*backup_20261015.json和任务分支新提交后再续接，不能把旧备份688830a当作本轮数据已上传。没有新正式科研worker在运行。
