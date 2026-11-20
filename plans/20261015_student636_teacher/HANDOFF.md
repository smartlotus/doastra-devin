# 接续：学生636教师可恢复性准备

**当前事实更正（2026-10-15）：** 用户已明确批准原有范围，新合同已冻结，真实运行和独立保存数组审计均完成。两条教师续行均66动作/11查询成功；合计1428控制、2reset、22查询、163.328秒，零学生forward/训练/新增reset ID，无下游。该run已关闭，不得重复启动。见[当前结果及交接](../../reports/student636_teacher_20261015/HANDOFF.md)。下方为准备阶段历史记录，其“等待批准/未执行”不再是当前状态。真实暂停恢复仍未实测。

已读取项目科研skill正文及science-first、runtime-capabilities、gpu-coexistence、versioning、project-map，沿用现有OpsPipeline和网页协作约定。单Agent推进，未启动本次新实验。

最新实证仍是两个既有B学生状态的原生资格核验通过：1296控制、2次reset、零查询/前向/训练。它支持这两个状态的忠实重建，尚不回答教师可达性，学生能力未因本次准备发生变化。此前N33替换配方的负结果和关闭决定保留。

下一笔预算的用途：两条冻结DDPM100教师续行，判断实际学生636状态能否在余下364步完成原任务。计划及解释边界见RESEARCH_PLAN.md。名义最多2024控制/2reset/122教师查询；暂停重建 allowance 总上限4048控制、4reset、每案例2尝试，查询总上限仍122。900累计秒在安全边界检查，单次已开始调用可能跨界；零训练、零新增reset ID，无自动下游。

代码为research/student636_teacher.py，用户入口为六个学生636教师续行BAT和operations/student636_teacher/entry.ps1；scripts/run.ps1仅新增对应路由。CPU新增11项和复用原生复制3项通过，实际静态校验/只读状态通过，真实发车入口使用未授权草案会拒绝且不创建run。具体身份见PREPARATION_VERIFICATION.json。真实教师、组合原生流程、真实暂停恢复、GPU共存和新worker独立性尚未验收。不能将工程准备称作教师可恢复或学生已学会。

合同草案dcf4b4208266e91281c1b04ea07ad7fc96eb61f0373e1a893dca10ab74b257f0明确launch_authorized=false。CONTRACT_DRAFT_V1.json为已过时历史草案，因后续范围检查修正而保留，不得启动。用户先前仅批准零查询的资格核验；正式新查询必须取得新指令，再另存冻结授权合同，不改旧资格合同。

旧资格合同漏列branch.py这一动态导入辅助文件。当前原始Git blob与备份41ca1ab的f9764c8fc894031883b1ec5ba0e529f19e0ec956完全一致；新合同显式绑定其SHA。这个溯源限制如实保留，不补改旧hash或宣称旧来源表完整。原始数值证据未变。

恢复代码版本时，先使用plans/20261015_student_state636/SOURCE_SNAPSHOT_V6.zip，再覆盖本目录SOURCE_ADDITIONS.zip；两个存档的联合内容已经逐字节核对覆盖本次226项源码/小型输入。此说明仅限代码/小型输入，不包含外部模型、环境或完整数据灾备。私人任务分支备份本次模块及必要补充存档；不改工作区HEAD/真实index，不夹带其他未完成工作。备份精确SHA见本机.runtime/student636_teacher_preparation_backup_20261015.json和任务分支远端。

网页端仍复用用户Chrome中的指定对话，最后健康检查成功，未重发既有任务。既有网页方向决策PREPARE_TEACHER_CONTINUATION的资格条件已满足，复用其条件建议；获得新增真实结果后再进行下一轮网页决策。论文当前八页修订稿及最终验证保持不变，见papers/20261015_stage_one_editorial_revision/README.md。无投稿。

精确下一步：等待用户批准上述教师续行范围；核对新授权和当前进程/资源、冻结合同、按六个BAT的既有机制执行；完成后逐数组审计两条轨迹和全部查询/实际动作，报告每个案例及失败范围，再将完整正负结果交给现有Chrome/doforastra做方向复查。不提前启动训练、扩大初态或重复旧资格实验。
