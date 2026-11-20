# 采样实现验收之后：双臂实验执行与结果闭环计划

日期：2026-09-23。本文件为新一轮本地计划与 AI Agent 交接，不是实验启动凭证。

## 当前执行记录（2026-09-24）

- G1恢复数值断言与G2离线双臂比较器已实现；附加完成支线级resource scope、同run pause/resume保护和只读双臂TUI。
- 定向验收：G1 CPU恢复夹具1/1（含逐tensor模型、loss、sampler RNG、optimizer状态比较）；采样/runtime/TUI/比较器14/14；operator14/14；采样合同8/8。真实500-update两臂仍未运行。
- 用户要求N9完全分离；本轮未检查或修改N9。未来两臂规格必须加入 `resource_scope=manipulation_lab`，GPU只在启动前检查compute应用，训练使用run-local STOP和支线worker lock。
- 本轮source变化使 `reports/sampling_validation_20260923/analysis_004/EXPERIMENT_SPEC.json` 的旧code identity不能再用于启动run。该历史规格保留；资源授权后须重新冻结新版本。seed未重审/冻结到新版本，P4仍未启动。
- 用户明确授权代码完成后更新GitHub。为避免推送到当前 `n5-ready`，本轮只会推送新的隔离 `codex/manipulation-sampling-execution` 分支。

## 当前执行记录（2026-09-23）

- 用户补充要求：训练可以随时协作暂停并从同一run无损恢复；新增轻量只读双臂TUI；支线与N9主线控制完全隔离。
- G1已补：CPU恢复夹具现在逐tensor比较模型、逐项比较loss/sampler RNG/optimizer state；S4冻结版的初始hash不因该断言而改变。
- G2已实现：`scripts/compare_sampling_arms.py`提供显式双run/spec/out的离线比较器，含合成负例测试；真实两臂尚未运行。
- 分支训练现支持`resource_scope=manipulation_lab`：该scope只看支线STOP/支线run和GPU compute快照，不读父项目STOP、campaign lock或全局Python命令行；共享项目旧scope保持原行为。
- 新增`sampling-monitor`只读TUI，1秒刷新两臂进度、ETA、checkpoint校验、采样trace计数；文件hash/trace摘要按文件mtime缓存。暂停与恢复使用同一run的显式CLI命令，TUI本身不启动或停止worker。
- 最终定向测试证据位于 `reports/sampling_execution_20260923/implementation_001/TEST_EVIDENCE.md`；本轮改动及边界见同目录 `DELIVERY.md`。resource/TUI/comparator专项最终为19/19通过。
- 用户指示代码完成后启动有界运行。E2于 `reports/sampling_execution_20260923/experiment_sampling_20260924_002/EXPERIMENT_SPEC.json` 重新冻结，使用branch-local资源scope；seed无冲突，初始hash相同，arm顺序uniform后balanced。
- 最终v1/v2 comparator、runtime、TUI专项为19/19通过；operator14/14、sampler合同8/8通过。完整命令和耗时在 `implementation_001/TEST_EVIDENCE.md`。
- E3实际结果：uniform 500/500、244.843秒；balanced 249/500、报告323.890秒（比300秒上限多23.890秒）。balanced checkpoint与partial trace完整有效，但两臂更新数不等，E4比较未运行；不得比较两臂验证L1、继续balanced或追加预算。结构化报告见该experiment目录。
- G2比较器在schema兼容修复后拒绝不完整balanced arm，未做预测、未生成指标、未打开test数组。N9未读取或修改。
- 比较器实测拒绝partial arm并且没有生成预测/指标文件；`SAMPLING_COMPARISON.json`明确`metrics=null`。
- 本轮只完成G1/G2和运行保护的代码/测试验收，未审计N9、未启动500-step arm。G1/G2等源代码变化使 `analysis_004/EXPERIMENT_SPEC.json` 中旧code identity不再适用于后续run；获准进入E2后需基于新源码重新冻结，不覆盖旧规格。

## 1. 下一步的决定

**从已实现的采样系统进入实验冻结和两组对照，不再重做采样实现。**

最新阶段结果是 [analysis_001 交付](../../reports/sampling_validation_20260923/analysis_001/DELIVERY.md)：S0–S3完成，S4–S7未运行。当前没有500-update采样效果对照，也没有新增闭环成功率。下一执行方先补两个小范围验收缺口，再在资源条件获准后执行既定两臂实验。

研究问题保持不变：对同一条训练示范，在同样模型、初始化、优化器、更新预算与天然评价分布下，motion-balanced起点采样能否改善水平动作拟合？不能提前认定采样稀疏性就是根因。

本文替代 [上一计划](../20260923_sampling_validation/NEXT_STAGE_PLAN.md)中的后续执行顺序，不撤销原预算、数据隔离、成功定义或N9边界。已有实现和证据保留；本轮不开展新模型、空间矩阵、StackTwo、实机或论文修改。

## 2. 起点、现场与权威输入

```text
PROJECT = C:/Users/28389/Desktop/doastraforgpt
LAB = C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab
BASE = LAB/reports/sampling_validation_20260923/analysis_001
DATASET = LAB/datasets/cube_place_cohort_a
SUBSET = BASE/SUBSET_AND_CANDIDATES.json
DIAG = LAB/reports/learning_repair_20260923/diag_002
```

以上为文档缩写，不是预设环境变量。命令工作目录为PROJECT；支线CLI参数中的runs/datasets/configs相对LAB。

先读根 `AGENTS.md`、`docs/AGENT_WORKFLOW.md`、`docs/RESEARCH_TRACKS.md`，然后读BASE的DELIVERY、TEST_EVIDENCE、SUBSET_AND_CANDIDATES和PLAN_OPTIMIZATION。只需要按需读取支线dataset/learning/evaluation/operator及采样测试；不遍历所有历史run，不访问doastra，不修改只读lerobot包。

当前未提交变化包括dataset、learning、evaluation、operator及相应测试；另有新subset脚本、诊断脚本和报告。保留用户对`test_dataset_recovery.py`的恢复mock修复及所有无关N9产物。不自动提交、清理、重建环境或还原任何现有改动。

### 已完成、可以继承的事实

| 项目 | 已有结果 | 本轮处理 |
|---|---|---|
| 原CubePlace链路 | 专家64/64；40/12/12；ACT3000更新；学生仍0/20 | 保留失败基线，不重跑原正式流程 |
| 全教师帧诊断 | train3552帧、validation1061帧；XY未优于零动作；主要接口检查通过 | 不重跑整个P1/P2，按原CSV引用 |
| phase统计 | 1664行episode表与64行样本加权聚合已生成 | 保留并引用，避免重复实现 |
| 采样实现 | uniform兼容；motion-balanced独立RNG；subset/候选身份、逐update采样记录、恢复合同 | 进入受限实验准备 |
| 定向测试 | sampler8项/0.108秒；operator14项/1.275秒；CPU恢复1项/59.542秒 | 这是记录中的执行证据，不是本次重跑结果 |
| 资源门 | 前序执行方没有获准检查N9共享资源状态 | 未解决；本计划不绕过 |
| 两个效果实验arm | 尚未启动 | 不生成“改善百分比”或宣称通过 |

固定subset已准备：episode `078b9f6ad66e1d92a7bc`，seed830005，88帧，dx移动3帧、dy移动14帧；候选起点M共17个：`0,1,2,3,42,43,44,45,46,47,48,49,50,51,52,53,54`。

已核对subset文件SHA256：`87a6d4259d42058f583cd5559558cfc833c97ea74352664deddfef6fa593ebd1`。候选集合hash：`add07f456f869fb29378fbe5b611ca1c8e74c36f9e5f3c6c376bb8eec1b4b4`。源bundle文件hash：`39470405b2cebf8eb14f14d79e0729bebb7c63db68a821b4ca37c66f31c5ef96`。执行时复核，不把文字常量当永远正确的证据。

## 3. 执行前仅补两个必要缺口

### G1：恢复等价测试补到参数级

当前 `test_sampling_training.py` 检查了模型键集合、identity、sampling contract、sample trace和trace hash，但没有逐tensor检查模型数值，也未完整比较loss/优化器状态。因此它证明“采样/身份恢复一致”，尚不能单独证明“新采样模式的完整训练数值等价”。

只在该测试补充：control/resume最终model tensor逐项相同、loss序列相同、sampler RNG相同；optimizer state按参数映射递归比较tensor、step与参数组。使用已有CPU两update夹具，不增加到500步，不扩成新实验。保留失败反例和精确日志。不要把新测试补充包装成已发现生产恢复缺陷。

若不获准运行真实CPU优化器夹具，可先写测试、完成纯逻辑检查，明确pending；不能mock掉真实生产资源检查去跑P4。

### G2：补齐两arm离线比较器，先测试再训练

已有诊断脚本可加载明确checkpoint、输出全offset预测，但没有直接产出“固定单episode、同预算两arm”的主指标及两道门。先实现小型只读比较入口（建议 `scripts/compare_sampling_arms.py`），复用现有加载/归一化/指标函数，禁止复制一套训练器。

要求：

- 必须显式传入uniform run、balanced run、冻结spec、输出目录；禁止搜索latest/best。
- 验证两arm最终500更新、同subset及候选hash、同stats、同模型超参/优化器/设备/seed、同初始参数hash，唯一有意配置差别为sampling_mode；run名、时间、采样轨迹和各自identity hash自然不同。
- 读取模型只使用观测字段，不带action标签进推理；teacher目标仅用于计算误差。
- 主评价使用所选88帧所有合法起点、offset0–3内有效目标，天然分布，不从balanced采样器再次采样评价集。
- 保存逐起点/offset raw预测、原目标、clip后预测、分轴分层分母；不得打开test样本。train/validation其他episode仅作预先指定的次要面板。
- 在已获得两arm模型前，用合成预测数组验证公式、空集合、零分母、尾部padding、缺checkpoint/更新数不符、额外配置漂移均不能PASS。不需要运行模拟器。
- 新增接口是待实现建议，不能在文档中声称当前已有CLI。实现后提供`--help`与真实可执行命令。

G1/G2完成后，sampler和旧diag无需反复重跑；只补受影响测试。不要因为资源门暂未满足而停掉这些独立开发工作。

## 4. 两臂规格：继承设计，冻结后不调参

两个arm均从相同随机初始化训练，不续训原step_003000。subset固定为上述一条train示范，归一化仍使用原40条train的统计量。

以下是**当前实现支持的TrainSpec字段**，执行方写入新的两份配置文件；路径在冻结时明确，不覆盖旧默认配置：

```json
{
  "updates": 500,
  "batch_size": 4,
  "learning_rate": 0.0001,
  "seed": 85201,
  "sampler_seed": 85202,
  "chunk_size": 16,
  "action_steps": 4,
  "dim_model": 128,
  "encoder_layers": 2,
  "max_seconds": 300,
  "checkpoint_every": 100,
  "device": "cuda",
  "purpose": "development_only",
  "resource_scope": "manipulation_lab",
  "sampling_mode": "uniform",
  "movement_threshold": 0.2,
  "movement_window": 4,
  "motion_branch_probability": 0.5,
  "train_subset_manifest": "reports/sampling_validation_20260923/analysis_001/SUBSET_AND_CANDIDATES.json"
}
```

balanced配置只将sampling_mode改为`motion_balanced`。85201/85202仍是候选，不能当成已经审计/冻结。85101/85102已用于CPU恢复测试，本轮不用。arm-order seed候选85203写进独立EXPERIMENT_SPEC，不塞给TrainSpec（它没有此字段）；使用明确的算法与库版本生成一次顺序并保存，两个arm串行。

在读取任何新结果前完成本模块相关种子审计，冻结：两份config hash、完整TrainSpec展开值、subset和action缓存hash、源码/runtime身份、初始化规则、执行顺序、评价公式、通过门槛、最大总预算、停止条件和输出路径。发生种子冲突只能在训练前另定并记录。

两个arm总共不超过1000次优化更新、600训练活跃秒。每arm最多500更新或300秒，先到者停止。若一方未满500，则比较状态incomplete；不能将不等更新数当成采样效果，也不能通过新run名重新试到理想结果。技术中断按原身份及累计预算恢复，科学负结果不重试。

保持原随机ResNet18+ACT、VAE/kl_weight、loss/padding归约、动作时序、四步执行、图像和六维状态、物体参数和成功规则。不要顺便加入预训练骨干、loss权重、额外观测或专家回退。

## 5. 对采样概率的审计

uniform为全部88个起点等概率。balanced逐样本用独立RNG抽Bernoulli(0.5)：一半概率从17个M成员均匀抽，另一半从全部88起点均匀抽。

因此最终抽中M的概率不是50%，而是：

```text
uniform: 17/88 ≈ 0.19318
balanced: 0.5 + 0.5*(17/88) ≈ 0.59659
M内单起点: 0.5/88 + 0.5/17
M外单起点: 0.5/88
```

每arm500×4=2000个样本；预期M成员样本约386与1193，实际随机频数应报告，不能强制改采样结果以匹配期望。统计每分支、每episode、每起点的计数，并检查全部索引都在合法范围、motion分支属于M。保存逐update采样轨迹及hash，恢复后不可重复/漏更新。

subset manifest原始状态`prepared_not_run`描述它被创建时的事实，不回写它为complete；实验是否运行由新run和新报告负责。

## 6. 固定评价与判定规则

对所选episode，每个t=0..87，预测16步，取offset0–3中t+k<88的有效目标作主指标。主集合共有 `88+87+86+85=346` 个有效起点/offset组合。每个轴用 `abs(target)>0.2` 筛运动行，分别保存实际n；组合不是独立科研样本，不能据346行声称有346个独立试验。

对轴a∈{dx,dy}：

```text
E_a = mean(abs(pred_raw_a - target_a) on moving rows)
Z_a = mean(abs(target_a) on the same rows)
R_a = E_a/Z_a
H = (R_dx + R_dy)/2
```

零动作与train-only中位数基线只来自原train；不得用validation/test重算统计量。raw为主，clip后为辅助，offset0-only、独立目标帧聚合、静止帧、dz/gripper与phase面板完整输出。

门一（小集拟合）：balanced两个水平轴均满足R≤0.5，预测P95−P05>0.05；P95/P05分母固定为主集合中该轴的全部有效预测（不只运动行），空运动集合不通过。

门二（单因素增益）：`H_balanced ≤ 0.8*H_uniform`，同时每个轴 `R_balanced−R_uniform ≤0.05`。若H_uniform≤1e-8，报告近零基线/无可分辨增益，不进行比例判断。数字是开发决策门，不是显著性检验。

不要使用现有“训练前/后闭环compare”直接比较这两个arm：其相同training_identity约束针对同一训练run，不适合不同sampler的arm。新比较器应显式核验仅允许的采样差异；不能删除旧compare的身份保护。

完整报告应分开写：代码检查通过、训练是否完成、采样概率审计、拟合门、增益门、闭环是否执行、研究结论是否支持。全局L1不能代替上述指标。

## 7. 有条件的短闭环检查

两arm完整且balanced通过两道门、资源许可也成立时，才允许进入后续开发闭环；默认本阶段先交付离线对照。若执行短闭环，上限保持每arm两个reset、合计4次、原240步、原成功判据。

- 训练场景复现seed830005单独标记`fit_diagnostic`，不能计入正式泛化；实现独立开发入口，不放宽现有evaluate的训练seed泄漏拒绝。
- 第二个为启动前审计并固定的新开发seed；原840000–840019已被看过，不当新独立确认。
- 输入仅RGB和本体状态；不能传M、phase、物体真值、专家action或控制目标来帮助学生。
- 若离线门未过，跳过闭环，不为看起来完整而运行，不打开空间矩阵。

若短闭环失败，不加loss权重再继续同一个实验；保存轨迹后决定独立的下一假设。隐状态/command target缺失仍为候选，但需要新观测/任务合同的单独方案。

## 8. 资源许可是唯一实验前置阻塞，不新增流程障碍

上一交付记录：用户称N9空闲，但执行方没有获准检查N9状态、STOP、锁或进程，故P4未运行。本轮规划也不检查这些信息。

后续Agent需要在开始计算前解决这一条真实冲突：

1. 当前用户如明确允许只读核实共享资源，可以用现有生产preflight检查STOP/锁/进程及GPU，并在明确空闲窗口串行运行；不得因此获得暂停、恢复、kill或改写N9的权限。
2. 用户仍不允许检查时，完成G1/G2中可做的实现和纯逻辑验证，状态记为`READY_FOR_RESOURCE_WINDOW`。需要协调方提供实际互斥机制，而不是静态口头“空闲”声明。不得自己伪造许可/空闲文件、绕过生产preflight或扩大测试mock的作用域。
3. 本文的规划请求不授权任何实际训练。以后用户发出按计划执行的开发指令，可在其授权和资源边界内完成有界开发验证；正式批量训练/采集/空间评估另需明确发车指令。
4. 用户要求的暂停/恢复保护适用于E3两臂：仅对明确run写`STOP`，在optimizer update边界完成checkpoint，保存模型、optimizer、Torch/NumPy RNG、sampler RNG、loss和sample trace；恢复绑定同一run与identity。`train-resume`只归档已确认退出且属于该run的支线worker锁，不删除checkpoint或旧证据。硬故障从最后一个已提交checkpoint恢复，未提交update允许重算，任何新run不得冒充续跑。
5. `sampling-monitor`为只读检测器，1秒刷新两个arm的状态、进度、ETA、STOP请求、checkpoint完整性和采样计数；暂停使用`run.ps1 pause --run`，worker退出后用`run.ps1 train-resume --run`恢复。关闭TUI不改变run。TUI和恢复机制定向测试通过后才能进入E2/E3。

测试中对preflight/should_stop的mock仅用于隔离夹具。已有CPU恢复夹具共4次更新不等于P4；新的真实arm不能复用这个mock。用户要求的原N9隔离优先，不建立新的全局看门狗、调度器或外部项目文件。

## 9. 具体执行顺序、停止与重入

| 步骤 | 工作 | 完成输出 |
|---|---|---|
| E0 | 核对analysis_001/hash及当前diff，不重跑旧全集诊断 | BASELINE.json，明确哪些证据仅来自已有测试记录 |
| E1 | G1恢复参数断言 + G2离线比较器及负例 | TEST_EVIDENCE.md，真实可执行的新CLI说明 |
| E2 | 获准资源只读检查、种子审计、冻结两arm | EXPERIMENT_SPEC.json、arm配置、SEED_AUDIT.json |
| E3 | 按冻结顺序串行运行，阶段控制遵守STOP | step_000000/step_000500、SAMPLING_TRACE、原始日志和累计预算 |
| E4 | 两臂最终checkpoint和初始化hash验证、同评价集指标 | SAMPLING_COMPARISON.json、逐样本CSV及分轴/phase汇总 |
| E5 | 仅满足条件时≤4次开发闭环；否则明确skipped | ROLLOUT_RECEIPT.json或未运行原因 |
| E6 | 根据结果交付，不追加参数试验 | DELIVERY.md、下一步分支和精确重入命令 |

输出新目录建议：

```text
LAB/reports/sampling_execution_20260923/<unique-id>/
LAB/configs/sampling_execution_<unique-id>_uniform.json
LAB/configs/sampling_execution_<unique-id>_balanced.json
LAB/.runtime/training/sampling_<unique-id>_uniform/
LAB/.runtime/training/sampling_<unique-id>_balanced/
```

上述目录和配置尚未生成，本次只交付计划。执行方先实现/冻结，再给用户真实路径；不能把占位符作为已可运行命令。已有入口可继续使用：

```powershell
# 从PROJECT执行，只有资源/授权门满足且真实配置已生成后才运行
& .\extensions\manipulation_lab\scripts\run.ps1 train --run .runtime/training/<arm_run> --dataset datasets/cube_place_cohort_a --config configs/<arm_config>.json
# 中断后明确同run，禁止寻找最新模型
& .\extensions\manipulation_lab\scripts\run.ps1 train-resume --run .runtime/training/<arm_run>
```

G1测试只在被修改且测试资源条件满足时重跑；采样逻辑不变则保留8项原验收，不机械全套重测。生产代码/配置变更后拒绝续旧冻结run是正确行为，不能改hash绕过。新comparison工具不应进训练数值路径；优先在训练前写好以免训练后源码指纹变化妨碍恢复。

## 10. 结果到下一计划的映射

- **未运行**：只交付“代码/工具就绪，资源门待满足”，不能再把开发测试称阶段实验结果。
- **两臂都不拟合**：该预算不能建立小集拟合，不能唯一否定采样；下一步比较优化能力/输入条件化等假设，单独立项。
- **两臂都拟合、balanced无额外收益**：保留uniform简单路径；不能宣称采样是根因。
- **balanced过两门**：仅支持该小集预算下的采样收益；下一计划才考虑多示范、多优化seed、独立闭环确认，不能直接用本结果讲泛化方法。
- **教师帧改善而闭环失败**：分析短轨迹和控制状态可观测性；不自动改环境。
- **开发闭环有成功**：给出真实分母和训练场景/新reset区分；需要新的正式home确认才能声称较可靠任务能力。
- **技术失败/未满500**：保留现场与预算，报告incomplete；不降低门槛、不换seed、不删失败。

## 11. 可复制给下一执行 AI Agent

> 执行 `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/plans/20260923_sampling_execution/NEXT_EXECUTION_PLAN.md`。采样器和subset已完成，不要重建环境或重做采样器。G1 tensor/optimizer恢复断言、G2双arm离线比较器及支线局部pause/resume、只读双臂TUI已实现并测试；先查看当前交付和测试证据，不重复不受影响的检查。禁止读写N9。没有资源/发车授权时只完成独立开发，不检查N9、不启动两臂。获准后重新冻结含新code identity的规格，再按uniform/motion-balanced各500 updates/300秒串行运行。保留用户diff、原0/20和历史产物；PASS、loss下降或小集门通过均不等于学生学会或泛化成立，不追加正式实验。
