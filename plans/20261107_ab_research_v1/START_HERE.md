# A / B 双研究支线规划包

版本：v1.0 / 2026-11-07

## 先读什么

- 研究者：human/A_HUMAN_PLAN.docx 与 human/B_HUMAN_PLAN.docx；同名 Markdown 为便于版本对比的等内容源。
- 执行 AI：executor/A_EXECUTOR.md 与 executor/B_EXECUTOR.md；两者都先读 shared/COORDINATION.md。
- 证据与查新：shared/EVIDENCE_AND_LITERATURE.md 与 SOURCES.json。
- 实验合同：contracts/A_CONTRACT_TEMPLATE.json、B_CONTRACT_TEMPLATE.json、CONTRACT_SCHEMA.json。模板为未冻结草案，不能直接运行科学实验。
- 第一批可运行工具：tools/preflight_inventory.py、tools/paired_stats.py、tools/check_contract.py；另有A的纯时间对齐参考实现plan_alignment.py和B的损失算术参考实现tolerance_objective.py。它们都不运行模型、仿真、云端或Git修改。
- 任务登记与首批派工：shared/GOALS_AND_TASKS.json、shared/TASK_BOARD.md、executor/DISPATCH_FIRST_BATCH.md。任务角色尚未分配真实agent。

## 两个长期目标

AB-A：冻结基础策略，研究在预算约束下是否采纳新预测/保留对齐旧计划，最终形成有机制证据和独立确认的新执行方法论文。

AB-B：固定执行接口，研究小模型的闭环保真压缩，最终形成无教师部署、同资源强对照和跨任务验证的新训练方法论文。

AB-A/AB-B 是新的研究命名空间，不是已有 CubePlace B1/B2，也不是把旧 S1/L1 的已关闭配方更名后重开。两篇方法论文是长期目标；创新性和有效性需经实际审查与实验建立。

## 本次已经完成与尚未发生

已完成：定向读取连接项目的最新协调文件、历史关键控制和负结果；核查一手先例；编写两份用户规划书、两份执行书、共享协调与证据边界；实现并本地测试只读清单、配对统计和合同阻断工具。

未发生：Windows工作区写入、远端agent启动、GPU训练、仿真、教师查询、已有ACT任务控制、论文提交或公开发布。doforastra当前暴露的是读取/检索接口；本规划包实际生成在本次对话的可下载目录，并非已写进你的Windows仓库。

拟落盘位置（不是已经创建的宿主路径）：
C:\Users\28389\Desktop\doastraforgpt\plans\20261107_ab_research_v1\

实际工作区如果移动，使用当前仓库根路径，不强行创建上述历史路径。Install-Plan.ps1 提供不覆盖既有目录的复制方式，只复制本规划包，不改变 .ops、实验状态或Git。

## 最短接手顺序

1. 既有 Root 核对 .ops/PROJECT.md 的实时状态与自身所有权；接受两条长期目标，但不改变旧STOP和UNKNOWN。
2. 将包复制进一个新的规划目录。运行工具生成CPU只读事实快照；完整模型大文件哈希按源清单另行资格核验。
3. 并行分派A0/B0查新与输入工作；统计审查者构建盲测与功效草案；不要同时启动两条重资源作业。
4. 依次补齐新合同里的实际端点、输入、软件、资源租约、预算、准入与终止规则，先完成新接口资格，再启动有限科学阶段。
5. 原始证据独立复算后，才判科学门；写作与格式工作最后发生，不能以完成PDF替代结果有效性。

## 本地工具命令

使用Python 3.10+。清单、统计和两份算术参考实现只依赖标准库；合同schema校验需要jsonschema 4.x（详见tools/requirements.txt）。缺少依赖时工具明确阻断，不自动联网安装，也不升级冻结科研环境。在项目根使用已批准的Python运行：

```powershell
python plans/20261107_ab_research_v1/tools/preflight_inventory.py --project-root . --output plans/20261107_ab_research_v1/local_acceptance/inventory.json
python plans/20261107_ab_research_v1/tools/check_contract.py plans/20261107_ab_research_v1/contracts/A_CONTRACT_TEMPLATE.json --mode structural
python plans/20261107_ab_research_v1/tools/check_contract.py plans/20261107_ab_research_v1/contracts/A_CONTRACT_TEMPLATE.json --mode launch
```

最后一条针对模板预期返回非零：未绑定资源和未冻结合同，不能发车。它不是失败实验。check_contract只能检查文档结构与阻断字段，不能替代现有运行器的真实准入、权限或哈希核验。

`python -m unittest discover -s tests -v` 在本包根运行测试。测试使用合成小数组检查代码，绝不能写入真实科研结果表。规划包发布时在本对话容器通过48项工程测试；宿主环境仍应复测。Install-Plan.ps1只经静态检查，未在Windows宿主运行；也可手动将整个目录复制到新的plans目录。

## 版本规则

任何数值、方法假设、主要指标或实验矩阵的改变，产生新版本并记录理由；已打开验证/测试结果之后不得倒改旧合同。下载包内SHA256SUMS.json覆盖交付文件自身；不是整个研究仓库或原始模型的哈希审计。