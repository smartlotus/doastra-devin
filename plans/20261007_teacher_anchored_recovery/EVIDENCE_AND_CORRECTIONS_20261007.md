# 本地证据、代码发现与结论修订
**2026-10-07｜配套 NEXT_DEVELOPMENT_PLAN_20261007.md**

## A. 证据索引与本轮实际阅读范围

工作区：doastraforgpt。初始读取时分支 `codex/research-skill-plugin-20261003`，commit `0f3f39629`，dirty=true。目录结果和文档日期只是定位线索；结果依据实际run的JSON。未重新执行本地GPU实验。

| 编号 | 实际读取路径 | 用途与范围 |
|---|---|---|
| S01 | `reports/skill_recovery_20261006/CYCLE_REPORT_20261006.md`；`MECHANISM_JUDGMENT.md` | 全文，71/84行；叙述结论，需要与代码和raw结果核对 |
| S02 | `reports/skill_recovery_20261006/MECHANISM_PROBE.json` | 全文608行；输入、特征、microfit、训练初态闭环、教师采样 |
| S03 | `research/skill_recovery/train.py` | 全文636行；确认最新训练为BC-only，不是KD/RL |
| S04 | `runs/rbc_spatial_seed5101_dc1b878fffb6/RESULT.json` | 全文29行；5000终点、39.7295mm固定训练子集诊断 |
| S05 | 同一run的 `config_used.json` | 全文170行；真实配置、image_mode、实际统计、microbatch与state |
| S06 | `runs/rbc_dev_h6_pilot_20261006/DEV_CLOSED_LOOP.json` | 850–896行，完整summary；1/20 vs 6/20 |
| S07 | `runs/rbc_dev_h6_5000_20261006/DEV_CLOSED_LOOP.json` | 1–160、810–894行；身份、部分逐集记录、完整summary；0/20 vs5/20 |
| S08 | `runs/rbc_dev_h1_5000_20261006/DEV_CLOSED_LOOP.json` | 850–896行；1/20 vs1/20 |
| S09 | `runs/rbc_dev_h1te_5000_20261006/DEV_CLOSED_LOOP.json` | 850–896行；2/20 vs3/20 |
| S10 | `runs/rbc_teacher_rollouts_20261006/TEACHER_ROLLOUT_RECEIPT.json` | 1–90行；40次尝试、28成功、12失败、时间；未重新累计全801行 |
| S11 | `research/skill_recovery/probe.py` | 全文989行；诊断对象、归一化、BN模式覆盖、特征提取、microfit与教师分歧 |
| S12 | `research/skill_recovery/train.py` | 与S03相同文件，不计为第二份完整阅读；误差reduction、模型模式、终点选择 |
| S13 | `research/skill_recovery/spatial_student.py` | 全文347行；实际消费stats与states_raw、空间编码器 |
| S14 | `research/skill_recovery/teacher_rollouts.py` | 全文342行；采集时序、终态复制动作、扩展schema、失败文件字段 |
| S15 | `research/skill_recovery/common.py` | 全文388行；loader允许schema、窗口有效长度、粗失败阶段分类 |
| S16 | `deliverables/ddim25_accelerated_sim_preview/MANIFEST.json`；`runs/rbc_ddim25_videos_20261006/FAILURES.json`；`research/skill_recovery/ddim25_demo.py` | manifest/FAILURES全文31/43行，demo全文438行；历史指标、失败选择性、权重未打包 |
| S17 | `research/skill_recovery/rollout.py` | 全文606行；H6/H1/TE、重置条件、配对index、服务路径、轨迹 |
| S18 | `research/skill_recovery/relabel.py` | 全文329行；当前未运行的纠偏实现与接口缺口 |
| S19 | `research/deployment_efficiency/g05_teacher_cache.py` | 390–510行；TeacherChunkServer、两帧队列、16步raw输出 |
| S20 | `workspace_info`；`list_directory(reports,research/skill_recovery,runs,deliverables/...)`；`plans/LATEST.md`；`AGENTS.md` | 工作区身份/结构与过时索引定位；目录不是全文阅读 |
| S21 | 先前附件 `PROJECT_SCIENTIFIC_RECOVERY_PLAN_20261006.md` | 通过Files完整重读672行；核对原计划承诺、条件分支与本轮修订 |

`research/skill_recovery/__init__.py`另全文读取21行。该目录九个Python文件的总行数：
21 + 388 + 438 + 989 + 329 + 606 + 347 + 342 + 636 = **4096**。
不包括对全仓其他目录全部源码的承诺；外部环境源码与checkpoint二进制没有在本轮完整审阅。

新teacher-only训练视图将在下一阶段按实际采集catalog构建。本轮没有逐条重验扩展bundle全部ID；“40+28=68”是周期报告与构造路径的含义，不冒充逐条完整核算。

## B. 按科学重要性排序的代码发现

### F01：BN对照被测量函数自身取消
**等级：确定的诊断实现缺陷；对失败的因果贡献未测定。**
位置：S11，`probe_input`的内部误差函数和BN模式切换。

控制流为：
```python
def executed_error_mm():
    model.eval()
    ...

for module in model.backbone.modules():
    if isinstance(module, BatchNorm2d):
        module.train()

error_batch = executed_error_mm()  # 又把所有BN变回eval
```
因此两个结果19.06059相同不能排除BN。重校准18.66064是另一个有限观察，不能修复这个不成立的对照。该旧学生测试更不能替代新R-BC的模式诊断。

反例文件在助手CPU环境捕获到三次BN前向模式 `[False, False, True]`；旧比较逐位相同，真正更换统计来源后输出不同。数字来自玩具网络，不是项目动作或成功率。

### F02：训练batch误差被当成部署拟合能力
**等级：确定的指标来源差异；尚未确定差异由哪些因素导致。**
位置：S04/S12。

13.2mm来自train模式随机微批训练日志，39.7295mm来自最终checkpoint eval模式固定64窗口。不能以误差下降作“分布外是唯一剩余问题”的依据。

建议在同一个window schedule上比较mode，并报告每episode分布。不用测试图像更新BN，不让诊断顺序污染下一分支。

### F03：image_mode标签不选择实际图像统计
**等级：确定的配置—实现差异；不是已证明的train/serve不一致。**
位置：S05/S12/S13。

生产路径直接构造 `StudentNormalization`，构造器使用 `stats['images']`。虽有一个classmethod会选择ImageNet常量，但生产train/server未走该方法。
当前新模型用的是train像素std（约0.13–0.30），不再是旧teacher的约0.001，也不是ImageNet常量。

保留历史解释，不直接替换已有模型normalizer后宣称旧配方获救。

### F04：声明归一化的state没有被模型读取
**等级：确定的路径差异。**
位置：S12 `build_batch_normalized`；S13 `encode`。

前者写 `states`，后者读 `states_raw`。两帧状态的宽度、时序确实增加了；归一化没有实际生效。服务器也传raw，因此不能自动称为部署错位。

### F05：四轨迹微拟合仍有明显误差
**等级：已测结果，不能把阈值解释得比证据更强。**
位置：S02/S11。

old终点53.4694mm，R-BC33.69285mm，闭环old1/4、R-BC0/4。
不能称为“容量足够且已学会，纯粹泛化问题”。同样，400次预算有限的优化失败也不证明网络永远无法拟合。

建议先64固定窗口，再4条轨迹；使用可延续学习率，明确实际单位。先确认原动作重放可完成，防止材料/环境差异伪装成学生问题。

### F06：教师分散、专家分歧和学生误差用了不同统计量
**等级：确定的指标定义差异。**
位置：S11 `probe_teacher_divergence` 与 S12 `executed_lane_error_m`。

- teacher spread：每坐标在4样本上的总体标准差，再平均，约2.82mm；
- teacher-expert：教师样本均值与专家的每坐标绝对误差，约17.33mm；
- student-teacher：**旧BC**与教师均值的每坐标误差，约16.16mm；
- microfit/R-BC日志：每步两个坐标绝对值之和平均。

即使都写mm，也不能直接按大小进行等价比较。四次采样还不足以覆盖罕见模式。没有执行“真实样本动作 vs 平均动作”的接触分叉，不能证明动作均值无害。

### F07：空间/yaw探针测的不是新R-BC的完整空间表征
**等级：确定的测量对象限制。**
位置：S11 `probe_representation`。

旧BC的GAP被保留为2048维；所谓spatial特征先在512通道上平均，仅剩196维。这样并非“完整空间token与GAP在同等探针下比较”，更不是新R-BC的表征上界。
线性yaw拟合差可提示问题，但不能独立证明图像没有yaw信息，也不能直接判定空间网格路线无效。

### F08：H1/TE对照基线被混用；TE方向不同于公开ACT实现
**等级：确定的叙述差异；当前TE变体的有效结果保留。**
位置：S06–S09/S17。

同模式旧BC是H6=5/20、H1=1/20、H1TE=3/20，不能统一写成5–6/20。
项目TE使用 `exp(-coeff*age)`，age0为最新，因此正系数偏重新预测。
公开LeRobot ACTTemporalEnsembler明确w0是最旧，正系数偏重旧预测。该差异不意味着已有TE结果作废，而是它测试了另一个融合约定。
0.01系数下单个16-step块内相对权重差异不大，不能据此断言融合方向解释整个技能崩溃。

### F09：扩展材料schema与训练loader不匹配
**等级：确定的新数据消费阻塞，尚未运行的新分支。**
位置：S14 `build_extended_bundle`；S15 `load_bundle`。

输出 `rbc-extended-data-bundle-v1`；loader只允许 `g05-data-bundle-v1`。
此外写配置CLI未暴露bundle选择，尽管底层build_config有bundle_path参数。
新计划不能给出“直接运行现有命令即可训练68条”的虚假操作说明。

### F10：教师终态重复最后动作被当成有效新动作
**等级：确定的标签边界问题；不能解释尚未使用这批数据训练的R-BC失败。**
位置：S14 `collect`。

最后执行动作后，collector存o_T并再append a_(T-1)，action_frames按新数组长度计算。
应按实际T切片；o_T可以保留，额外动作必须无效。此问题影响下一训练阶段，不能倒果为因说它造成刚完成的旧40条训练失败。

### F11：“失败transitions”实际上只有末态两标量
**等级：确定的保存内容差异。**
位置：S14，`FAILED_TRANSITIONS.npz`写入部分。

仅存final_dxy、final_yaw_error_deg。没有RL所需转移。采集器可能曾在内存有完整frames，不等于它们已写入文件。重新设计保存时只做未来研究所需部分，不需要全项目重建数据平台。

### F12：纠偏查询会集中在最早的失败episode
**等级：确定的未执行分支设计问题。**
位置：S18，先收集所有captures再`captures[:queries]`。

rollout阶段correction_rows仍为空，所以用其长度检查query cap无效；一个1000-step失败约100个capture，200queries可能基本落在前两条。
下一版要在采集时按episode/阶段分配配额，而不是最终顺序截断。

### F13：纠偏“合格”只代表finite，没有证明能恢复
**等级：确定的语义限制。**
位置：S18。

保存raw16步chunk，qualified只检查finite；尚无训练adapter清楚消费teacher[1:7]。
下一版区分label_valid、takeover_progress、recovery_success。不要对所有teacher动作宣称胜过学生或专家。

### F14：“full-state”还没有完整恢复等价证据
**等级：确定的声明范围不足；具体缺失是否影响环境需实测。**
位置：S18 `capture_full_state/restore_full_state`。

保存qpos/qvel/ctrl/time/target body/act，但未展示wrapper计数、目标缓存、mocap、求解器warmstart等与实际环境相关的状态闭合。原录制动作的重放也未逐步核验等价。
纯教师动作标签可通过在线原位查询绕开大部分恢复问题；真正需要分叉时再明确完整状态契约，不先建设通用回放系统。

### F15：开发初态有更严格筛选，不能直接对比历史教师成功率
**等级：确定的筛选规则；接触筛选存在可疑ID类别比较。**
位置：S17 `materialize_dev_resets`。

该规则排除 dxy<=15mm **或** yaw<=5°，比“排除已经同时成功”严格。
接触计数把body ID与contact.geom1/geom2比较，应核查geom→body映射。
这些不取消同轮同初态模型比较，但它们限制了与历史教师80%的直接横比。

### F16：配对index、wall_s和失败阶段是辅助字段，不应过度解释
位置：S17/S15。
- old_bc的paired_reset_index在rbc append之后计算，比rbc偏1；当前summary按同顺序计算，尚无证据说明这改变了当前成功计数。未来以condition/reset键配对。
- trajectory.wall_s实际是网络生成时间之和，不是环境/渲染完整墙钟；使用总elapsed或真实timer。
- reached_near包括初始态，接近目标不等于策略主动推进；stage是粗标签，不是因果机制判决。

### F17：六个失败帧包是选择性案例，不是六次无条件评测
位置：S16 `record_failures`。
循环只保存失败，直到收齐6个或达到扫描范围。不能用6个失败文件计算成功率。
保存的是NPZ图像帧而非完成的MP4；外部checkpoint字节未打包。预览有研究价值，但“完整可移植交付”仍未成立。

## C. 哪些事实可以保留，哪些结论必须降级

**保留：**
R-BC组合配方的单seed负结果；H6/H1/TE实际成功数；教师28/40采集结果；输入统计量；旧模型特征探针数值；有条件的教师分歧观测。

**撤回或降级：**
“BN不是失败机制”；“新模型已准确拟合，只差分布”；“每个模式均输给5–6/20的旧BC”；“ImageNet归一化配方已按声明执行”；“本周期再次否定了对齐KD”；“失败数据已可直接供RL使用”。

**尚未测试：**
新28条教师轨迹的训练收益；FTE-6；真正BN模式对照；新的空间模型yaw可读性；在线学生状态纠偏；RL提升；新候选的多seed确认。

## D. 本轮独立反例执行结果

环境：助手CPU容器，torch2.10.0+cpu。没有挂载或加载用户checkpoint、没有连接用户MuJoCo。
- BN旧模式比较：两次前向BN.training均False，逐位相同；
- 修正比较：BN.training=True，玩具输出出现差异；
- 只改normalizer的image_mode文字而stats不变：输出不变；
- 扩展bundle schema：被复现的现行loader条件拒绝；
- 同一误差例：MAE_coord=3mm，L1_action=6mm，证明单位相同不代表指标相同；
- 条件计算：0/20 Wilson上界16.1125%，配对0vs5精确双侧P=.0625。

这些反例支持的是**控制流/指标解释修订**。没有提供新模型成功率，不能被本地执行者改写为“已经修复/已经通过GPU验证”。

## E. 科学优先级

F01–F07影响根因排序，优先解决并马上进入能力实验。
F09–F14只在相应训练/纠偏分支即将执行时处理。
F15–F17作为报告和交付范围修订，不用它们再开启全仓稳定性专项。

本轮不建议把这份问题清单逐项变成独立gate、独立审批或独立科研实验。目标是识别并恢复技能，不是让测试列表无限增长。
