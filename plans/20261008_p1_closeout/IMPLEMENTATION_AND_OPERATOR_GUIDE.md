# 2026-10-08计划开发与发车说明

## 当前任务

来源：`webhelp/NEXT_RESEARCH_AND_PAPER_PLAN_20261008.md`。本次用户要求完整准备，正式实验等待新的发车指令。单Agent开发，未启动正式训练或闭环评测。旧S1论文、FTE权重、D与短接管负结果保持历史身份。

研究问题：同样24条新增教师轨迹下，任务教师表征的FTE配方相比合理ImageNet BC是否有实用收益；拟合与闭环为何分离；部署及教师在线成本是多少。代码验收不回答方法是否有效。

## 可操作入口

| 入口 | 行为 |
|---|---|
| `发车P1研究计划.bat` | 完整计划：先P1论文收口，再独立长期准备中的固定实验与条件分支 |
| `发车P1论文收口.bat` | 仅P1；两个入口使用同一个明确run，不能重复建跑或改变已冻结范围 |
| `暂停P1研究计划.bat` | 请求暂停当前run，阻止自动衔接；不会强杀进程 |
| `恢复P1研究计划.bat` | 仅恢复`runs/p1_closeout_20261008`的冻结范围，已完整阶段跳过 |
| `监控P1研究计划.bat` | 只读TUI，Q仅关闭；F/R/P/方向键不控制 |
| `查看P1研究计划状态.bat` | 查看run、阶段、所有者、错误及日志 |

底层统一走`scripts/run.ps1`；`operations/p1_paper/entry.ps1`固定run。WMI派发独立worker，关闭Agent或发车窗口不控制worker；停机/重启后须手动恢复。代码修改后恢复拒绝身份漂移，不能改hash绕过。

## 逐项映射

| 计划内容 | 实现 / 产物 |
|---|---|
| M0问题、引言、相关工作、方法、已有结果、证据主张 | `papers/20261008_task_representation/manuscript_en.md`、EVIDENCE_MAP、historical_results.csv |
| M1同24/4轨迹、合法六步窗口、两帧两相机关节状态 | `research/p1_closeout/data.py`；逐标签测试对照原FTE缓存 |
| M1两个固定BC、各两个种子 | `model.py`、`training.py`；两层256头，共享ImageNet ResNet18 GAP；3,000更新、有效batch64；head3e-4/backbone1e-5；固定终点 |
| BN说明、参数/预处理/训练成本 | 两臂BN统计固定eval，微调臂affine可训练；RESULT记录训练窗口、参数和累计墙钟；recipe比较不冒充单因子 |
| M2保持对照 | `evaluation.Hold`；捕获初始mocap XY绝对目标，40个历史筛选状态；记录位移、首次达标、接触字段覆盖 |
| M3新100状态/800回合 | `evaluation.py`；八策略实例共享有效物理状态，逐状态指纹核对，技术缺失暂停恢复；种子区间20271001起，执行前重查 |
| 逐种子、配对、不确定性及失败例 | ANALYSIS、main_results.json、paired_results.csv、episodes.csv、behavior_examples.json；Wilson、配对bootstrap和McNemar |
| M4统一成本 | `cost.py`；8模型依次同设备float32，同原始观测到物理动作CPU数组；冷加载/首调用/热p50/p95分开；视觉参数和驻留内存计入 |
| M4完整英文稿、四图、局限、数据、复现 | `paper.py`；最终结果后自动重建英文稿/图PNG+PDF/表；未执行主图2/3明确占位 |
| 结果正负均成稿 | 稿件结果段从原始单位复核，低分不扩大矩阵，保持成功不删除，科学未分辨如实报告 |
| 长期第一步条件生成头 | `long_term.py`的4分量对角Gaussian mixture action head；两个种子，24/4不变，冻结教师表征，独立开发20状态对照匹配FTE种子；属于强基线 |
| 长期第二步等幅结构机制 | 2mm向量RMS，iid/x/y/跨六步persistent；同20状态；记录实际噪声、轨迹和阶段；不把扰动敏感当作实际学生失败原因 |
| 机制后单因子目标 | 固定x/y配对区间排除0时才做；相应坐标权重2；同架构同数据同预算uniform/weighted、各两种子、独立20开发状态；未满足则科学关闭，不强制训练 |
| 长期第三步第二任务 | CubePlace原生四维[dx,dy,dz,gripper]，20固定初态×5结构；脚本专家受控扰动诊断，jaw不变，饱和和IK拒绝记录；不声称学生跨任务迁移 |

## 暂停、恢复、预算与资源

训练在完整optimizer更新处保存模型、optimizer、Python/NumPy/Torch/CUDA RNG、采样器状态、计数；constant LR无需scheduler/scaler。保留当前、上一checkpoint及1k/2k/3k里程碑。未提交仿真回合重算；检查每六步重规划点，已提交回合按稳定键去重。正常暂停响应上界为当前完整更新或六个仿真步及checkpoint写入；真实GPU/驱动挂死不承诺该时界。

P1固定累计阶段墙钟上限：四训练各4h；保持诊断2h；七个非教师final臂各2h；教师8h；八成本各0.5h。总计44h，含加载/当前进程计算，排队等待另记阶段dispatch墙钟。此预算是准备配方，只有用户发车才授权使用；用尽停止，恢复不加预算。

长期固定上限：两个生成头各2h、各20状态对照各4h、机制4h、条件uniform/weighted四训练各2h与评测4h、CubePlace2h，合计最多30h。条件未满足不支付对应12h。以上不是会全部消耗的预测。重型GPU和渲染串行，CPU线程4，梯度累积microbatch8，复用现有GPU共存准入，不终止其他项目。

Git代码备份不包含训练恢复大文件；输入/checkpoint保留本机。正文教师既有训练数据及历史成本未知，不能写成仅24条示范从零学习。全文参考来源继承用户计划，投稿前尚须核查完整书目信息、作者和声明，未授权外部投稿或公开数据。

## 真实验收与范围

隔离预演目录`.runtime/p1_rehearsal_20261008_v2`：两BC各1更新和finite六步forward；训练1步暂停/2步恢复；两FTE有限forward且无U-Net；DDPM参考六步forward；100有效候选状态和物理指纹；3步保持；MDN2更新；CubePlace5个2步尝试。均仅工程预演，不是科学结果。

`.runtime/p1_lifecycle_check_20261008_v2`：Windows WMI独立CPU worker；launcher退出、无关CPU/observer退出后同owner；重复派发拒绝；暂停约0.18秒；恢复80唯一单位无重复。未覆盖整次正式GPU运行、宿主强制结束/断电或真实机器人。

已完成56项相关检查（开发过程中版本）；最终新增链路跳过/身份漂移/嵌套恢复验证以交付报告中的最新测试票为准。预演、测试日志和精确身份见`reports/p1_preparation_20261008/`。未来正式实验后的学生能力、机制支持、方法新颖性仍待原始结果。

## 失败与重入

状态FAILED：查状态入口所示log，保留run与错误；同输入同源码、旧owner退出后使用恢复入口，技术异常不造失败分。预算用尽不自动补；输入/代码漂移不自动重写身份。根STOP若属于另一个有明确scope的工作，现有common仍保守阻止新链，先由拥有该STOP的操作协议核对，不自动删除。

这套入口与历史P1 repeat-home诊断不同，避免把旧`operations/p1`当作新论文计划。完整链先产出P1稿件，再执行长期段；长期不构成P1交稿前置条件。
