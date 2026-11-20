# 操作手册（仿真专家版）
本手册与docs/SIMULATION_EXPERT.md、docs/STUDENT_RUNBOOK.md共同生效。

## 模块
core：路径、配置、条件、原子文件与统计。
runtime：输入指纹、GPU检查、锁、离线缓存、仿真数据资源验收。
backend：ACT A0、ACT Step1、ACT A2、Diffusion真实评估。
workflow/campaign：任务身份、记录、恢复、阶段推进、报告与终验收。
expert：无渲染试算、接触几何、闭环推动、质量门。
expert_data：RGB记录、重放、分组、清单、PyTorch Dataset、输入检查。
expert_cli：单独开发验证与正式采集命令。

## 模型来源
ACT和Diffusion直接读取lerobot内指定checkpoint；所有ACT配置共用权重。
专家不依赖这两种策略选动作，而使用MuJoCo状态与物理试算。
不要把专家成功当作ACT或Diffusion成功；两类结果分开报告。

## 隔离
唯一运行入口scripts/run.ps1：cwd本项目、Python -B、local缓存和TEMP。
不执行旧脚本main，不把任何输出写回lerobot。
专家预测只修改独立MjData；实时物体除reset以外仅经mj_step改变。
float32动作转换与旧评估环境一致。旧float64开发版本保留，不能用于新正式生成。
质量门验证单集动作重放和输入hash；声明覆盖范围，不冒称全系统零写入。

## 资格与失败
神经nano检查执行完整性，不看3步成功率。
专家资格使用4个已知开发回归案例，必须全部通过质量门；不是论文成功率。
资格失败停在长跑前；正式生成中失败案例保留，不重抽种子掩盖。
初始即达标不能算高质量示范。
生成完成但某训练单元没有足够合格轨迹时，标覆盖不足；不得声称足够做全部训练对照。
代码/数据/资源错误与专家未完成任务分别处理。

## 结果入口
每阶段analysis子目录：summary、paired、离散曲线、report。
确认阶段有Holm校正配对检验。
专家子目录：manifest、receipts、episodes、dataset、train_statistics、gate、terminal。
campaign的demo_resources描述质量/来源/覆盖，而不是等待真人。
FINAL_REPORT总结流程完成范围，不给没有证据的模型优越性结论。

## 统计限制
重复推理按初态聚类，无重复组Wilson，重复组保守Hoeffding区间。
离散轴向采样不构成连续可靠面积；开发选点与独立确认分开。
专家正式数据的种子holdout不等于目标空间holdout。
后续训练需独立实现并验证归一化、学习曲线、跨位置性能与同预算对照。

## 恢复
用原run路径和不变的配置/代码恢复；已提交数据不覆盖。
有界I/O重试；硬故障暂停并保留现场。
断电后需要恢复命令，没有自动开机服务。
专家尝试启动前预留预算，防止崩溃把该尝试耗时清零。

