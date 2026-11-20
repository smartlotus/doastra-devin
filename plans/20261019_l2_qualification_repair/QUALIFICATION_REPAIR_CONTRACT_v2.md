# L2 教师／观测／接口资格修复合同

contract_id: `L2_QUALIFICATION_REPAIR_20261019_v2`  
status: `REVISED_PROPOSAL_ONLY_AWAITING_SCOPED_Q1_REVIEW`  
experiment_execution_authorized: `false`  
active_experiment: `NONE`  
adopted_training_method: `NONE`

## 1. 本轮补正什么，以及授权到哪里

用户在获知原 L2 的 M1 失败及“先补一份资格修复合同”的建议后，要求“按照你推荐的开始进行补正”。本轮据此完成合同、已有材料的 CPU／静态核查、离线判读工具、网页审议和备份。原 L2 的新 MuJoCo、渲染、教师、采集和训练限制不被这一份文件自行解除。

Q0 的只读／纯 NumPy 开发允许在本轮完成。Q1 原生同步诊断、Q2 教师与 RGB 补证均为分别明确的待授权操作；网页 ACCEPT、本文件生成或合成测试通过不授予发车权。没有隐含的 Q1→Q2→训练自动链。旧 L2 v1 的 M1=FAIL 永久保留；将来补证只形成新版本资格，不覆盖旧门。

当前目标是恢复可判断性：究竟是测量参考刷新时点不一致、观测缺失，还是教师确实不能完成所选任务？没有预先选定 residual、adapter、mask 或新教师，也不开展旧局部配方搜索。

## 2. 已有证据与竞争解释

| 解释 | 已有支持／反证 | 最小区分观测 | 不允许的推断 |
|---|---|---|---|
| H1 派生位姿刷新与当前 q 不同步 | reset 误差极小；运动后 reference parity 0.176/0.387mm；源代码先 mj_step 再图像／q 读取；同 q FK 与原生一致 | 同一实际状态、渲染前后、clone刷新前后，记录 q/time/xpos 与 NumPy FK | 源码／官方文档或拟合滞后不能独自证明本机误差原因 |
| H2 变换、索引或参考对象不一致 | 同 q 原生检查削弱纯 NumPy FK 实现错误；无法排除历史参考身份／阶段差异 | 具名 hinge→qpos 地址、Fixed_Jaw body 原点、完整 q/model 身份；刷新后仍超过原容差则停止 | 不得改阈值、改参考点或拟合平移来过门 |
| H3 目标／阶段信息不足 | 初始 condition-ID BA0.80 是必要信号；缺中间同步 RGB；joint-history 近邻代理未改善 | 未来固定时间窗的真实当前／过去 RGB、关节和动作，按 root 分离 | 条件分类不等于语义定位；高维近邻增误不等于历史无用 |
| H4 教师任务覆盖／控制能力不足 | 固定教师 home3/4、shift3/16；同一成功判据未合格 | 只有在资格链产生了新的有区分力条件后，才在新开发 roots 做前置教师可行性筛查 | 不得把换 root、重复同一教师或位置到达冒充新机制／完整成功 |

所有历史 P2、D1a、D4 和论文结果不改。原 0.01mm reference 门失败、same-q PASS、拟合滞后残差和 teacher gate 是不同证据；不能相互替换。Q0 来源指纹和原代码段在 `reports/20261019_l2_qualification_repair_v1/Q0_STATIC_SOURCE_AUDIT.json`、`SOURCE_ORDER_EVIDENCE.md`。

## 3. Q0：本轮可执行的材料／设计补正

1. 读取并固定源代码、XML、原审计、输入和论文指纹；不 import 环境或神经策略。
2. 核查 `PushT.step → get_observation → predicate`、`backend.truth` 和 Renderer 的 Python 调用顺序；核对 authored actuator/joint 名称。当前静态 XML 解析不足以确定编译后 option 继承，timestep 以已有原生记录为背景，未来 Q1 仍必须实际检查0.002s和每控制50步。
3. 将 Q1 三类结果判读实现为纯 CPU 工具，用合成证据核验“不误晋级、缺失不补 PASS、旧门不可被覆盖”。这些 fixture 不是原生同步验收。
4. 写出明确的 Q1／Q2 预算、记录格式、分支和退出条件，交网页审议后本地逐项处置。

Q0 PASS：必要输入可定位，旧52份输入及论文哈希不变；没有原生／GPU／渲染／教师／更新；合同不把后续原生阶段写成已授权或已执行。Q0 本身不是 M1 PASS。

## 4. Q1：最小原生同步鉴别（待单独明确授权）

### 4.1 问题与固定对象

仅区分 H1／H2／观察操作副作用。复用同一 pinned SO100 XML、MuJoCo3.3.7 与原 NumPy FK；不重新训练、加载教师或重新执行旧正式单元。几何、相机、动作坐标和成功阈值不变。只写新 run，外部 LeRobot 源码只读。未来实现采用不加载策略／dataset metadata的薄诊断入口，不能直接实例化会导入torch及准备backbone的RealBackend；用`-B`避免向外部来源写bytecode。

技术 reset seed 提议固定为2036101900；发车前只核验其未出现在声明的旧开发／保留池，不查看新初态效果来挑选。该技术样本仅验证接口，不是 teacher feasibility、训练数据或独立确认。

### 4.2 两条固定技术分支

两分支从相同初态、model目标字段、完整 integration state 和 RNG 开始，执行完全相同的6条技术动作。动作是起始 mocap XY 加固定毫米级偏移：`(0,0),(1,0),(1,1),(0,1),(-1,0),(0,0)` mm；进入原物理box前作有限性检查，不扩大边界、不夹紧越界动作、不接硬件。

- U：原路径对 live data 取观测；canonical 位姿／图像只在独立 native copy 上计算。
- S：live data 只推进同样的固定动作；观测来自该时刻的独立 copy，先 `mj_kinematics` 与 `mj_camlight` 再渲染。它是诊断采样路径，不直接替换生产环境。

完整 integration equality 指 MuJoCo3.3.7 的`mj_getState(..., mjSTATE_INTEGRATION)`：time/qpos/qvel/act、plugin、ctrl/applied forces/eq_active/mocap/userdata及warm-start，记录实际state mask、长度、dtype、数组和独立重算SHA-256。不能只比较五个关节或一个布尔值。另绑定XML/include/assets及compiled-model/runtime-option/joint/body/camera身份，model目标字段、Python／NumPy／环境RNG和current_step。登记全部可能影响转移的callback/plugin；默认无自定义callback，非空且无法证明闭包／内部状态可复制时直接STOP，不临时禁用它来过门。copy过程及观察顺序用单调event ordinal、host monotonic时间区间和实际sim time共同审计；真实相机曝光时间不在该合同中被虚构。

每条控制仍为50次 mj_step。两个分支逐控制完整 integration state 及 RNG 必须一致；否则判为观察／复制副作用，立即停止。一个 renderer 按明确顺序串行切换 data，每次实际取图前 update_scene，不能把上一次场景或旧图像当当前帧。原生 copy 的具体 API 必须在本机实现资格中确认，不能把 Python copy 外形等同于完整状态复制。

### 4.3 每个 checkpoint 的记录

reset及6个控制终点，共每分支7个 checkpoint，固定顺序记录：

1. 渲染前：control index、substep计数、实际 `data.time`、host monotonic 时间、完整 integration hash、qpos/qvel、具名五关节、raw Fixed_Jaw xpos/xmat。
2. top update_scene前后、render前后、side同样过程，逐项比较 live integration、q、time、derived pose；每个实际图像有独立 frame ID、生成序号、观测索引、相机和哈希。
3. 从同一完整状态得到的 clone，保存刷新前后 reference，计算原 NumPy FK 对 raw／canonical Fixed_Jaw XY 的误差。clone刷新不得更改 live q/time/RNG/model目标字段。
4. 保存 raw 与 canonical 的 block/goal/body/site 对照，并用原15mm且5°同刻 first-hit 谓词分别审计；不得将 reference refresh 导致的标签变化偷偷当旧任务成功。
5. 给每帧记录模拟状态时点和同步 renderer 调用时间区间。本仿真没有真实相机曝光时钟：physical exposure仍 `NOT_APPLICABLE/UNKNOWN`，不得用host调用时间冒充硬件同步。

### 4.4 数值门与分支

- 具名关节地址／dtype／单位正确；当前 q 与对应观测一致；没有 future state 或 privileged pose进入 learner输入。
- clone canonical reference 对 NumPy FK 最大XY误差≤0.00001m；沿用严格数值阈值，不由结果调参。
- 原状态同一步 U/S integration 与 RNG 逐字节一致；观察／clone操作不增加 physics 或 time；所有 call/count/frame/index 可对账。
- 若 raw违反容差、canonical通过且不改live状态：`REFRESH_PHASE_SIGNATURE_REPRODUCED`，仅支持该诊断的刷新解释。再区分 canonical图像／任务标签是否改变；历史原因尚不能由这个新诊断反推为已证明。
- 若 canonical仍失败：`CANONICAL_PARITY_FAIL`，停止；回到具名参考、几何／索引解释，禁止试多个偏移／相位系数。
- 若 raw与canonical均通过、旧现象未出现：`NOT_REPRODUCED`，保留 UNKNOWN，不称修复完成、不扩控制数救现象。
- 若 observer改变live状态、U/S物理链不一致或关键记录缺失：`OBSERVER_OR_PROVENANCE_FAIL`，停止，不启动教师。

纯CPU `snapshot_adjudication.py` 只分类已经提交的摘要，不验证其布尔声明、哈希、时间顺序或counter。它不是Q1资格verifier。未来Q1必须另产出`Q1_EVIDENCE_VERIFICATION.json`，由独立的模型无关CPU重读程序从原始snapshot/frame/event/counter记录重算integration/model/RNG/frame哈希，检查全部14个branch/checkpoint及6个phase顺序、零额外物理／时间变化和资源实账；不能直接抄写worker的True。没有该独立验收，即使分类器返回刷新signature也维持`Q1_NOT_QUALIFIED`。原生copy和验收实现目前均未运行，代码审查/fixture不能替代实际原生资格。

即使 Q1 显示仅审计参考有差异、policy输入／物理行为不变，也**不自动支付 Q2**。必须说明新教师筛查相对旧D1a能增加什么信息；单纯“换一批root再试一次”不足以晋级。若需要采用新同步观测协议，先明确它相对原协议的唯一变化、source diff与资格，作为新协议，不伪称与旧D1a同协议。

### 4.5 Q1 资源硬上限（提案，非授权）

单进程、单场景owner；scene/model constructor≤1，native data初建／完整copy累计≤128，renderer≤1；两分支共12controls／600physics steps；实际render≤64；clone kinematics≤64、camlight≤64，`mj_forward`额外调用≤0（reset既有调用单列≤2）；teacher／neural／optimizer均0。总wall180s、输出64MiB、diskfree floor2GiB；超过或未知调用立即停止并计入attempt。不得扩帽或隐式重试。

执行入口实现后沿用现有`scripts/run.ps1`／命名BAT及STOP约定；本合同不虚构已可运行的Q1 launcher。Q1实现、fixture、原生预演分别验收。停止在最多6控制的有界技术分支终点；异常立即关闭该诊断，不杀用户或其他owner进程。

## 5. Q2：新开发池教师＋同步RGB补证（待Q1判读及另行授权）

### 5.1 准入

Q1原生证据已审计；新观测／reference规范已固定，关键接口无未解释错误；科学审议说明新增信息价值，必要的本地代码资格完成；对Q2的明确授权存在。Q1的授权或网页意见均不等于Q2授权。若Q1只是审计层修正且不足以改变教师可行性判断，Q2保持`NOT_ADOPTED`，不因流程顺序自动运行。

不新建“教师恢复算法”。只允许原固定DDPM100身份、双相机／五关节、原预处理、raw horizon16、服务索引[1:7]六动作、1000控制上限及预先固定单随机实现。若要更换teacher、目标表示或动作坐标，另立科学合同；本Q2无替换分支。

### 5.2 输入、划分和门

提议8个全新开发root：2036101901至2036101908，逐个交叉home、X−30、X+30、Y−30、Y+30mm，共40科学单元。inference seed固定为root+1007101，一次实现，无best-of／replacement。未运行root不得查看后换号。所有初始成功、技术失败、UNKNOWN保留原注册身份。

发车前从既有D1a四root、P2/旧方法二十root、历史扫描二十root、L1保留100key及明确旧池索引生成排除清单并核对完整性；不能只用“数字看起来不同”。同一root跨五条件为一个cluster；不同seed不保证物理状态独立，初态fingerprint另核。

前4roots固定为probe-development，后4roots为probe-held-out；同一root所有条件/帧不跨划分。该held-out仍是新开发审计，不是M3独立确认；不得用分类结果挑教师或改变预处理。除八个开发root外不预消费未来独立确认池。

教师预注册准入为：40/40有效、home≥7/8、shift≥24/32、每shift≥6/8。主success始终原阈值的同刻first-hit；位置达到单列。不用小样本gate宣称总体稳定性，不池化旧D1a。全部完成后判断，不加早期救分或事后更换样本；超预算/UNKNOWN则`INCOMPLETE_NOT_QUALIFIED`。

这个新门是更强样本下的前置可行性规则，不是重写旧D1a；旧3/16及旧门FAIL保持。若教师失败，停止Q2版本，不采学生数据、不训练residual/adapter。

### 5.3 同步数据与存储

完整保存每控制的关节、动作、query／lane、success审计状态、实际sim time、frame hash和来源。每次神经生成保存完整raw16、实际served6和selected action及normalization身份。

为控制磁盘，不保存完整视频：每个原始query t保存实际输入所需的t−1/t双相机RGB（t0重复须flag）；每t=0,60,120,…的预注册诊断锚点保存t−5…t的合法六帧，另存初始／终止帧。缺帧不得补用future/final图；其他tick只保存真实图像hash，明确`PIXELS_NOT_RETAINED`。六帧阶段比较只能在这些预定锚点开展，不从结果挑有利窗口。

在1000controls下每单元保存的唯一观测索引最多398，每索引两相机；40单元的RGB原始字节上界4,792,811,520（约4.46GiB），另留工程资格、metadata/native状态及封装余量，输出硬帽6GiB，空闲底线2GiB。启动需可用≥8GiB；不复制教师权重。仅在有manifest／哈希／可复算摘要且另有删除授权时考虑历史空间回收；本合同不删除任何历史证据。

### 5.4 Q2 成本上限（提案，非授权）

科学units40，另外最多1个6-control工程资格单位，资格不算科学效果；总attempts≤43，未知科学单元不重放。累计controls≤40006、physics≤2000300、generations≤6681、denoising steps≤668100；正常实际render≤80176，无额外图像生成或未计warmup。policy/backend model constructor各≤3：工程资格1、正式进程1、最多一次完整单元边界暂停后的恢复1；没有第三次以外的reload。恢复不得存在pending科学单元，UNKNOWN不重放。所有加载／重新验证时间计入当前累计stage和总15900s硬帽，不重置时钟。新source身份修复不得静默改封印。

43个attempt slot固定分工：40个不可替换科学单元、1个六控制工程资格、E1一个零物理／零教师的构造前preflight故障记录、E2一次仅在完整单元边界的安全恢复请求。E1/E2不得生成新科学root／动作／标签，不得重复失败/invalid/UNKNOWN科学单元。preflight失败后只可按既有输入与合同重入；涉及source/设置变化必须另审。第三个constructor只供E2，不能拿来反复试加载／筛教师。若某阶段已耗尽预算或需要更多恢复，本版本终止为INCOMPLETE_NOT_QUALIFIED，不扩帽。

stage caps：preparation600s、qualification300s、teacher screen14400s、audit600s，总15900s；这是上限，实际ETA UNKNOWN。旧D1a约4509s仅是成本参照，不能保证新阶段时长。GPU allocated/reserved各≤6GiB，headroom≥512MiB、RAM admission≥2GiB、单GPU／渲染owner；独立低频观察器，不让AI持续盯守。STOP在完整科学单元边界保存；一个单位最多1000controls，不能承诺任意指令中断无损恢复。

## 6. Q3：新观测审计与是否重写M1（不得自动训练）

只有Q2教师门与输入资格通过，才分析其预注册诊断帧。固定旧解释性probe及一个合法RGB+joint短历史分析，不搜索多种特征、历史长度或网络。公开所有camera结果、root分层和缺失；threshold、split、root bootstrap单位和统计family写入该阶段机器可读合同再计算。旧黄色heuristic只测condition-ID必要信号；部署语义标签需独立论证。

最低需检查：新held-out roots上条件信息；真实当前RGB+joint与短历史的动作冲突／阶段审计；教师随机性、距离尺度／维度、padding和同一轨迹依赖；完整成功／位置gap与阶段对应；无privileged目标／contact／future输入泄漏。阶段truth只作离线审计，不直接用作部署输入或未经证明的部署phase标签。

若未得到源一致、可重复且能区分机制的证据，`NEW_M1_NOT_ESTABLISHED`并停止；不得用condition分类或更小loss代替full-task行为。若所有原L2必要条款在新合同下满足，形成`NEW_M1_QUALIFIED_FOR_M2_DESIGN`，只允许准备一个新M2提案和独立审议，不自动运行M2。恢复／DAgger还需要learner-induced状态的合格标注证据，Q2教师自身轨迹成功不替代它。

## 7. 输出、真实性和退出

Q0：当前静态审计、来源指纹、竞争解释表、纯CPU判读逻辑／fixture结果、网页全文／本地处置、交接和精确私有备份。

未来Q1：原生caps/实际counter、每phase snapshot与图像身份、raw/canonical误差、live/integration/RNG差异、判读/UNKNOWN、receipt与不可覆盖manifest；失败、未复现或缺记录均停止，不暗增预算。

未来Q2：新root排除清单、冻结source/protocol/teacher身份、全部注册/提交/有效/无效/UNKNOWN/NOT_RUN分母、每condition和每root结果、成本、frame/chunk/time日志、独立审计与新门；teacher fail保持fail，不换teacher或新抽样救分。

任何阶段都不改旧门、旧论文或独立SmolVLA。作者、投稿、公开发布与实机运动无授权。当前只有Q0可完成；Q1/Q2状态由真实的新授权和运行证据改变，不能由本文件或评审意见自动改变。
