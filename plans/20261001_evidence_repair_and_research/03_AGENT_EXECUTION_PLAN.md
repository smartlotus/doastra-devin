# AI Agent 执行计划：证据修复、可执行合同与有限研究推进
版本：20261001-r1｜实施对象：本地具有项目文件与终端权限的 Agent

## 0. 执行边界与完成定义

本文件描述将来在本地实施的工作。本轮文档生成者没有执行下面的任务。表中代码路径、测试名和 CLI 均为**拟新增接口**，不是声明仓库现在已有这些文件。

用户将本包交给本地 Agent 并授权实施后，默认许可范围限于 A00–A09 的离线审计、隔离开发、CPU 单元测试和文档修订。不自动授权 GPU、图形渲染、专家采集、学生训练、闭环 rollout、远程付费计算、模型下载、实机或 git push。后续 B/C/M 阶段必须持有各自新协议的明确授权；旧 RC0/RC1 授权不能跨版本复用。

软件完成：A00–A09 的验收成立，或准确交付有限的阻塞清单及不受阻塞的已完成部分。科研完成：某协议产生 `POSITIVE_DEV`、`NEGATIVE_VALID`、`INCONCLUSIVE` 或 `TECHNICALLY_INADMISSIBLE` 等合法终态。不能把“必须得到正结果”设置成退出条件。

### 0.1 保护对象

保护历史 S1、N9、旧 V1/V3、RC0、RC1、C01 的冻结配置、原始收据、轨迹、checkpoint、source archive 和原决策。允许新增修订分析；禁止重写旧哈希、替换模型或将缺失补成失败。

保留当前 dirty tree 的全部用户改动，特别是已删除的 `Pause_RC1_Pilot.bat`。禁止 `git reset --hard`、`git clean`、批量覆盖、未经授权恢复删除和自动推送。

只在 `doastraforgpt` 范围内产出；外部 `so101-workspace` 和模型库只读。不读取无关私人目录，不跟随链接进入相邻项目。任何活跃运行的依赖代码都不得修改。

### 0.2 推荐产物目录

```text
plans/20261001_evidence_repair_and_research/       # 本包及后续修订
reports/research_audit_20261001/rev_001/          # 全仓 inventory、审计、差异和结果修订
research/audit_20261001/                         # 新离线审计模块
tests/audit_20261001/                            # 审计/调度/数学 fixture 测试
scripts/research_audit_cpu_20261001.ps1          # 拟新增 CPU 专用入口
```

为 lab 内新训练实现选定目录前，先检查 `identity()` 的全目录 glob：**增加一个文件也可能改变旧运行身份**。A00–A02 首先输出审计与 patch 方案；A03 起仅在确认无活跃受影响运行、有原源码快照并满足受控修改条件后落代码。不能一边修改工作源树一边继续恢复旧冻结 run。

## 1. 依赖图与优先级

```text
A00 工作区快照/运行保护
 └─A01 全仓代码与计划覆盖 + 依赖身份
    ├─A02 RC1/RC0/C01/N9 结果与登记修订
    ├─A03 CLI/授权/STOP/锁/状态传播
    ├─A04 数据谱系、split、暴露与统计
    └─A05 观测、动作、归一化与执行合同
         └─A06 共同采样与统一训练入口
              └─A07 一致性数学/部署路径/有效掩码
A02+A03+A04+A05+A06+A07 → A08 集成与反例验收 → A09 交付与准入
A09 → B00/B01 RC0 跨队列复验（授权）
A09 → C00/C01 CubePlace 学习能力修复（授权；与 B 重负载串行）
B 成立 + 方法差异审核 → M00/M01 单候选开发试点（授权）
M 开发通过 → M02 功效/确认冻结 → M03 独立确认（授权）→ M04 研究发布
```

以下任务不能通过写一句 “PASS” 完成；必须生成机器可检查的证据。接口细节及数值合同见附件 04。

## 2. A00｜工作区快照与保护

**输入**：实际当前工作区、git 状态、现有运行清单、当前文件系统权限。  
**动作**：
1. 记录 root、branch、HEAD、UTC 时间和本地时区；记录 tracked/dirty/untracked/deleted 状态，不修改它们。
2. 查询本机进程、GPU/渲染占用、有效 STOP 与锁；读取 PID 和创建时间，不能只凭 PID 判定所有者。
3. 原子写 `BASELINE_SNAPSHOT.json`：每个准备修改文件的原始字节 SHA256、未提交改动清单、受保护路径、已有外部依赖。
4. 若存在活跃实验，继续不触及依赖的只读审计；修改任务输出 patch 并标记 `BLOCKED_ACTIVE_RUN`，不得停止他人进程。
5. 无法判断占用时按未知处理，不擅自删除锁或 STOP。

**输出**：`BASELINE_SNAPSHOT.json`、`RUNTIME_OBSERVATION.json`、`WRITE_SCOPE.json`。  
**验收**：只读前后 protected 文件哈希相同；所有写入位于批准的新目录；快照包含已有删除。  
**禁止**：将文档所记 RTX/依赖版本冒充本轮实时测量。

## 3. A01｜补齐全仓语义覆盖与依赖清单

**输入**：当前源码、脚本、测试、配置、计划和登记表；本包附件 06 的已读范围。  
**动作**：
- 递归枚举第一方 `.py/.ps1/.bat/.js/.ts/.json/.yaml/.toml` 与计划文档；记录目录分页、链接、二进制和读取失败。生成 inventory，不先执行或 import 所有脚本。
- 对每个第一方代码文件写一条阅读记录：作用、入口、副作用、输入/输出、关键依赖、对应测试、读到的行区间。对每份计划写版本、状态、授权边界、与新计划的冲突。
- 将 generated data、历史源码 archive、第三方只读镜像、秘密材料分别登记。不能把“文件已列出/已哈希”伪装成“已语义理解”；不能悄悄忽略未跟踪脚本。
- 追踪 source closure：trainer、evaluator、driver、分析器、跨目录 helper、静态资源、外部库源码和配置。解析器遇到坏 JSON/YAML 必须显式记录；不能像某些历史 scan 那样静默 continue 后宣称完整。
- 读取 `PLAN_REGISTRY.md`、项目级与扩展级 LATEST、历史 amendments；建立 `plan_id → supersedes/status/evidence` 图。登记表本身是待核对象，不是最终事实。

**输出**：`FILE_INVENTORY.jsonl`、`CODE_REVIEW_NOTES.md`、`PLAN_STATUS_MATRIX.json`、`SOURCE_CLOSURE.json`、`UNREAD_OR_BLOCKED.md`。  
**验收**：第一方源文件与计划的覆盖率有精确分母；所有未读文件有原因；没有 unresolved 的执行关键路径。一般历史材料未读可以保留限制，不能宣称全覆盖。  
**停止条件**：关键入口/依赖无法读取，阻断涉及它的修改和发车，但不阻断其他可独立完成的工作。

## 4. A02｜从已有收据重建结果和状态

**输入**：RC1 主矩阵所有 manifest、jobs、episode receipt、trace hash、progress/ledger；RC0/C01/N9 对应已有证据。  
**动作**：
1. 由 manifest 定义 expected jobs，逐 job 校验身份、seed、condition、task、实际 delta 和终态；不以目录存在代替有效回合。
2. 对每个已记录 episode 校验 trace SHA256。必要时调用只读验证函数；若验证器本身未过可信检查，采用独立最小解析器并记录差异。
3. RC1 主空间矩阵与先行 home 检查分开，输出 `planned/observed/eligible/excluded/failed/missing`；区分 policy failure、技术失败、预算中断。
4. 复算附件 01 的计数和等权效应；实际原始证据不同于转录表时以更底层验证结果为准，并生成 reconciliation diff，不能强迫它匹配本包。
5. 核对全部 12 个 RC1 manifest 的任务和半径；核对训练报告是否均真正达到 step_005000、预算合规以及 checkpoint 身份。
6. 重建预算时间段和恢复开销，说明 600 与 845.735 秒的口径关系；缺少材料则写 `UNKNOWN`。
7. 新建 `RC1_CORRECTION.md/JSON`，保留停止投入决定，修正科学解释。经校验后再更新项目的当前索引；旧报告不改写。
8. 对 S1/N9 建影响映射：共享到哪个模块、哪个版本、哪个结论。不因某个 lab bug 自动污染整个历史项目。

**输出**：`JOB_AUDIT.jsonl`、`CONDITION_COUNTS.json`、`RC1_CORRECTION.md`、`CLAIM_LEDGER_V2.json`、`BUDGET_RECONCILIATION.json`、`HISTORICAL_IMPACT_MAP.md`。  
**验收**：每一数字能追溯至一个唯一 job 集合；缺失仍缺失；旧输出 SHA256 不变；不混任务/窗口/半径；计数总和恒等式成立。  
**不做**：补跑七个缺失回合；补跑任何旧关闭项目；读取本不需要的新盲测结果。

## 5. A03｜修复父级调度、授权与操作安全

**修改目标**：优先新增受控 wrapper 与共享状态适配，必要时给当前 driver 做最小 patch；不重建一套无关平台。  
**动作**：
- 所有新启动入口无参数时仅帮助或状态；start/status/resume/pause 互斥。
- `start` 校验协议 digest、run root、task、conditions、预算、source closure 和用户授权范围。所有未知/缺字段 fail closed。
- 父级读取子级结构化 receipt。`PAUSED` 停队列、`BUDGET_EXHAUSTED` 终止该预算身份、`FAILED` 停止依赖节点；不能将 exit 3 当作完成。
- 全部 expected jobs 已有有效终态且符合合同后，才能产生 campaign COMPLETE。暂停不是失败，技术失败不是策略失败，完成收集与预算合规是两个独立字段。
- 使用唯一根目录解析 STOP；保留底层正确保护。resume 不能静默删除用户总 STOP。
- 复用原子锁机制；测试两个父级同时启动、PID 复用、外来锁、未知所有者、暂停后恢复。只可归档已证明死亡且属于该 run 的锁。
- 预算已耗尽的身份禁止自动恢复。结果文件存在也必须检查完整性和身份。

**输出**：最小 patches、`DRIVER_STATE_CONTRACT.json`、CPU 反例测试。  
**验收**：模拟 11 complete + 1 partial 时父级必不 complete；无参数/缺授权不 dispatch；并发仅一个 writer；运行保护路径单一；三种终止状态不互换。  
**关键限制**：不为方便测试绕过真实发车门；测试用临时目录和 fake worker。

## 6. A04｜数据家族、暴露与归一化

**动作**：
1. 为每份示范建立 `generation_queue/base_seed/family_id/attempt_id/source_trace_sha256`。shifted attempt 的独立 seed 不等于独立 family。
2. 原始数据不重分；对旧数据输出交集审计与已暴露记录。新版本 split 必须按 family 划分，再生成 frame/window。
3. `train/calibration/validation/test` 的使用范围逐字段登记；tau、lambda 选择、pair table、normalization 分别记录 consumed IDs。
4. Train-only 统计只从新协议允许的 train 记录拟合；两个对照使用同一物理 scale，不能每臂不同缩放后宣称同一物理损失。
5. 保留 attempted、accepted、selected、emitted windows 和 weighted ESS 的独立字段；不互相代换。
6. 验证 task_reference 来源；保留仿真目标坐标的 disclosure，禁止未经新合同添加物体真值。

**输出**：`LINEAGE_AUDIT.json`、`EXPOSURE_LEDGER_V2.json`、`STATS_AUDIT.json`、数据准入验证器。  
**验收**：合成 home/shift 家族跨 split 必被拒绝；同家庭改文件名不能绕过；更改任何 source byte 导致校验失败；用 test 校准导致失败。  
**不能做**：以重新分割已暴露旧数据的方式获得“新的盲测集”。

## 7. A05｜观测、动作和执行语义

**PushT**：核对 224 RGB×2、5 joints、2D 绝对 mocap action；EE_REL 的观测时刻锚点、16 步 chunk、单次归一化/反归一化、队列清空/reset、末端 FK 地址映射和输出单位。

**CubePlace**：核对 6 joints 与可选 goal reference、delta×0.008、gripper 方向、控制器 `self.target` 状态、clipping 顺序、IK 与实际位置的区别。保留完整任务成功定义。

**动作**：
- 从合法固定样本建立 encode/decode round-trip；测试边界/NaN/shape、chunk 起点和跨 episode reset。
- 核对 FK joint 映射，不能一般性把 actuator ID 当 joint ID；当前资产若恰好同序，也要写显式断言。
- 记录 command target 与 measured FK 的区别。若历史 trace 没有足够控制状态，就写 `NOT_RECONSTRUCTIBLE_FROM_THIS_TRACE`，不编造重建。
- 对 `FK+cumsum` 只能选择“经过检验的命令重建”或“明示代理”之一；不得在文案中混用。
- 实际安装 LeRobot 的源码只读核对并取 SHA256；记录 model、pre/post processor、CVAE posterior/prior 与 queue 接口。

**输出**：`INPUT_ACTION_CONTRACTS.json`、`ROUND_TRIP_REPORT.json`、`SERVING_PATH_AUDIT.md`。  
**验收**：见附件 04 的数值容差；不存在额外真值输入；两臂输入集合一致；部署不读取专家未来动作；无法验证项阻断对应方法实现。

## 8. A06｜共同采样与统一训练入口

**目标**：能实施干净的“损失不同、帧曝光相同”对照，同时保留历史普通 BC 的原行为作为 legacy 路径。

**拟新增接口**：
```python
class BatchSchedule:
    def draw(self, update_index: int) -> "BatchSpec": ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...

class BatchSpec:
    # 序列化字段，不绑定具体实现库
    sample_refs: list   # episode_id, start_frame, source_hash
    pair_slots: list   # home/shifted row positions and pair_id
    valid_horizon: list
    augmentation_seed: int
```

**动作**：
- 独立 schedule seed；各臂 consume 同一个预生成或可重放 schedule。不能以 arm 名生成不同配对批次。
- 新 `PAIRED_BC` 也走同一 paired schedule；lambda=0 只关闭正则，不切换到 legacy uniform 数据流。
- common initialization、数据 normalization、checkpoint 步数、optimizer、梯度累积、clip 规则保持一致；记录每 update 的 schedule digest。
- pause/resume 保存 sampler、Python/NumPy/Torch RNG、optimizer、budget 和 current update。
- 若方法需要额外 forward，公开记录额外成本。不要把“batch 相同”写成“FLOPs/运行时间相同”；不要为了制造等时长对照浪费计算。

**输出**：共享 schedule/训练适配接口、`SAMPLING_EQUIVALENCE.json`、恢复测试。  
**验收**：三臂逐 update 样本序列相同；lambda=0 与同入口无正则 reference 的参数/optimizer/RNG 在确定性 CPU fixture 上一致；中断恢复没有跳步/重复曝光。

## 9. A07｜一致性实现的数学与模型路径

**动作**：
1. 为新的定义写纯 NumPy reference，再写 Torch 实现；先确定单位、坐标、horizon reduction，再讨论 lambda。
2. 两侧 valid/padding mask 取交集；零有效步、零总权重均产生有限可微零。
3. 权重只能由授权的训练专家材料生成；明确 phase 是进度分箱还是物理接触，不能混称。记录 family 级覆盖而不仅 pair 数。
4. 同一 lambda 下，uniform 权重和 constant positive 权重应按定义退化为相同值。
5. 检查 ACT 部署分支。需要部署路径正则时，显式调用不接收专家 action 的可微路径；不能仅把 policy 切 eval 然后无意关闭梯度，也不能在原 posterior hook 上换个名字。
6. 比较 helper 与 trainer 的 reduction，禁止矩阵 1-范数和全元素 L1 求和不经说明混用。
7. 记录 lambda、tau、mask、loss scale、pair table、deployment branch 与 extra-forward count 的 identity。

**输出**：reference loss、实际训练 loss、gradient tests、`LOSS_CONTRACT_V2.json`、`LATENT_PATH_TEST.json`。  
**验收**：手算一致、padding 梯度为零、交换/平移不变量符合定义；lambda=0 整条链退化成立；GT-action 缺失或变化不改变已定义的部署分支输出。  
**停止条件**：实际库不能实现要求且需修改只读外部库时，输出阻塞与项目内适配方案，不改外部库、不声称方法已实现。

## 10. A08｜集成、反例和预算验收

运行范围为临时 fixture 与已批准 CPU 检查。不得启动科学训练或真实 rollout。ACT 最小 CPU 路径检查若必要，限制合成数据、最多 3 updates，独立标记 development fixture，不与科研成本/成果混合。

至少包含：
- 计数反例：七个缺失不成为失败；混 task/radius/reset window 被拒绝。
- 家族反例：同 base_seed 跨 split 被拒绝。
- 语义反例：重复 normalize、chunk 中途 re-anchor、错误 gripper 符号被检测。
- 正则反例：pad/phase/latent 路径变化按合同响应。
- 操作反例：无授权、总 STOP、未知锁、budget exhausted、child paused、corrupt checkpoint。
- provenance 反例：更改 Python driver 或跨目录 helper 同样导致新身份变更。
- 恢复反例：CPU fixture 不中断 vs 1+2 updates 恢复，在确定性环境中等价。
- 写入反例：不得触碰历史受保护路径或外部依赖。
- 测试发现：unittest、pytest 及其他已发现框架分别列出 collected/passed/failed/skipped，禁止以一个入口覆盖所有框架的假设代替发现。

**输出**：`TEST_REPORT.json`、文本日志、失败 fixture、`RESOURCE_ESTIMATE.json`、`PROTECTED_DIFF_REPORT.json`。  
**验收**：关键测试无 fail/不解释的 skip；所有失败有定位和复现命令；测试确实被收集，不只存在文件名。

## 11. A09｜交付、文档与停止点

**动作**：
- 生成 `RELEASE_READINESS.json`，枚举各任务状态与证据文件 SHA256。
- 更新当前索引需引用新的 correction report，保留旧状态历史和 supersedes。
- 将新 CLI 的 `--help`、参数、退出码、运行根、输入 schema、输出 schema 写入 runbook；示例先跑 fixture，不含默认 launch。
- 输出 B/C/M 的 `READY_FOR_AUTHORIZATION` 或明确 blockers。没有新授权即在这里停止重负载，不能复用旧标记。
- 无论研究是否可继续，交付完成的软件、正确负结果和未解决限制。

**总验收**：`SOFTWARE_ACCEPTED` 需要 A00–A08 全部满足关键门；`RESEARCH_NOT_YET_CONFIRMED` 应同时保留，二者并不矛盾。

## 12. B00/B01｜RC0 跨队列复验（条件阶段）

**进入条件**：A09；源代码、数据准入和资源报价已冻结；新用户授权。  
**设计**：附件 04 的 P-B；2 新队列×2 seeds×2 arms，8 students、2,000 eval attempts。新的优化/重置种子从结构化 registry 分配，不在计划中随意造号。

**实施顺序**：
1. B00 生成完整协议与数据尝试计划，分配 lineage 和 seed，验证预计成本不超过申请封顶。
2. 授权后采集固定次数，验证 accepted 数和 family；不足即结束该数据版本。
3. 共享配方按固定顺序执行，训练终点固定 step_005000。prefix 属于原训练日程，不另挑最佳模型。
4. 所有评测使用已冻结新窗口；同 cohort/optimizer 下两臂配对。
5. 从新收据自动计算队列层结果、home guard、缺失与成本。
6. 达门 `POSITIVE_DEV_REPLICATION`；未达 `CLOSE_REPLICATION_AT_THIS_VERSION`；技术不合格单列，不冒充负科研结果。

**禁止**：重用旧历史池称为独立；结果后换 seed；用 pooled 2,000 回合产生虚假的独立样本量。

## 13. C00/C01｜CubePlace 名义学习能力修复（条件阶段）

**进入条件**：A09；离线诊断已完成；没有与 B 并行的重作业；独立授权。  
**选择规则**：发现明确合同错误就只比较该修复；没有明确错误才允许提案“随机 vs 固定预训练视觉初始化”。不能同时改变两因素。  
**设计**：P-C，2 seeds×2 arms、固定 10,000 updates、200 home attempts；保留完整任务终点与原输入披露。  
**验收**：两个候选学生各至少 10/50，平均比匹配对照高至少 10 pp；该门是新工程准入提案。  
**终态**：`BASELINE_QUALIFIED` 或 `BASELINE_NOT_QUALIFIED_CLOSE_VERSION`。不通过就不开展 CubePlace 空间方法矩阵；不恢复 500 条示范扩充计划。

## 14. M00/M01｜单候选方法与开发试点（条件阶段）

**进入条件**：相关任务基线合格，A07 语义测试通过，最新文献差异审查完成，数据合格且有独立授权。

**M00：先冻结问题**
- 附件 04 的 P-M 是一个候选模板，不是已认定创新。优先 PushT；保持 RGB+5 joints，不引入部署物体/目标真值。
- 明确与 relative action、RoCoDA、Foci/metric-interaction 路线的差别。差异若仅是工程修复，归类为基线/复现，不强行立项方法论文。
- 最小三臂：PAIRED_BC、UNIFORM_CONSISTENCY、VALIDITY_WEIGHTED；同帧、同 lambda、同部署分支定义。旧普通 BC 结果作为历史参考，不能拿来替代 paired-BC。
- 配对材料不足、控制状态不可解释、预算不合格时，终止于 `METHOD_NOT_ADMITTED`。

**M01：有界开发**
- 提议一个合格训练队列、2 优化种子、3 臂，共 6 学生；5 conditions×50 resets，1,500 次评测尝试。
- 配对专家采集和校准成本另计入同一批准总预算，不把已有数据宣称为免费。
- 主投资门见 P-M；失败后不追加 lambda/seed/cohort，交付完整负结果与实现。
- 通过只能称开发信号，不与 B 的独立表示复验合并成方法确认。

## 15. M02/M03｜功效设计与独立确认

**M02（CPU）**：
- 使用开发阶段的簇结构与保守方差范围，模拟候选样本量设计；该计算不是新增实验矩阵。
- 报告队列层方差、训练种子变异、reset 配对、失效/缺失率、最小可检测效应、区间覆盖和成本。
- 定义两个主要比较的多重性处理、home 非劣阈值、一次性分析与停止规则。
- 输出唯一可执行设计；无预算内可识别方案则 `UNDERPOWERED_FOR_CONFIRMATION`，不得发车。

**M03（新授权）**：
- 使用未进入开发/选择的队列与重置；协议、代码、终点和模型选择全冻结。
- 不进行中途显著性查看和结果驱动扩样；技术状态可以监控。
- 完成后自动形成 positive/negative/inconclusive 之一；独立复核者从收据再生成主结果。
- 跨任务主张需要第二任务自己达到能力门和确认要求；不能用 PushT 数据替代 CubePlace。

## 16. M04｜最终开发与研究交付

输出可离线检查的 release：源代码、依赖锁、下载许可与资源清单、schema、操作手册、测试证据、数据/checkpoint locator、分析器、结果和限制、暴露/成本账本。

提交前做“干净目录复现分析”测试：只用发布包和明确可取得的资源产生相同主表；不可公开字节给出可检查边界，不能虚称开源可复现。论文每条主张需映射 claim → analysis → jobs → data/code identity。

有效终态包括“软件完整交付但方法负结果”。结束后归档，不让 Agent 自动创建下一套未授权候选。

## 17. 拟新增 CPU 入口的使用合同

先实现并验收附件 04 的 wrapper，然后才使用以下命令。它们**不是当前已有命令**：

```powershell
# 在 doastraforgpt 根目录；禁止换成全局 CPU Python 来伪装生产环境复现
.\scripts\research_audit_cpu_20261001.ps1 inventory
.\scripts\research_audit_cpu_20261001.ps1 reconcile
.\scripts\research_audit_cpu_20261001.ps1 test
.\scripts\research_audit_cpu_20261001.ps1 package
```

wrapper 应复用已审阅 `scripts/run.ps1` 的环境约束，绑定已核实生产解释器，强制 CPU fixture 模式、禁止网络/下载，不将未知子命令转发给实验入口。科学发车独立命令、独立授权，不属于此 wrapper。

每个任务完成后更新一次任务状态和证据路径；失败时报告原始错误、受影响范围和仍可完成工作，不用“全部通过”掩盖缺失。
