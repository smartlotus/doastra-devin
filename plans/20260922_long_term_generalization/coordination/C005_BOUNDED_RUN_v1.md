# C005/v1：V3多root纠正数据产率与完整能力试点

唯一执行Owner：01a1425a-d16e-7612-a366-4d9ce6d6d060；Planner：01a1429b-873c-7e61-972b-7734d16e0808。
权限依据：用户直接恢复科研并要求按推荐增加数据、三方协作要求及USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016。父决定C004R_DECISION_v1.md；网页主审及增量复核已闭合，不再重复。

## 唯一身份与目标

准备文件plans/20261016_multiroot_correction/CONTRACT_PREPARED_V3.json，digestdd68e4877f7fafec2a466de7588db1cc9c953fc31c855c30e926086f7b8ef03b。
目标run：runs/multiroot_correction_20261016。该路径此前没有科学MANIFEST/worker；启动前再次核实际状态。首次入口：

`& operations/multiroot_correction/entry.ps1 -Action launch -Decision plans/20260922_long_term_generalization/coordination/C005_BOUNDED_RUN_v1.md`

本文件派发后保持字节不变。执行端通过原入口另生成FROZEN_V3及执行digest，绑定本文件SHA；不得复用C003/旧版本身份。如果首次anchor前置发布失败且已存在FROZEN_V3、尚无MANIFEST，修复存储前置条件后按已测入口launch省略-Decision重入，不删冻结文件/锁。不对已有科学失败/完成run隐式重启。

本包实际增加不同新初态上的专家监督来源，并评估其用途；不是只继续规划。允许一次自动条件链：24来源→最多12专家→合格门→20/40盲选开发池→合法H6特征→四匹配端点训练→80完整评测＋4旧哨兵→原始审计/结果。注册短缺或预算耗尽保持有效终态，不补抽、不改门槛。

## 科学条件全部沿用V3

- train IDs2306101600–2306101623，总24，每source seed12；72步仍未终止留入口，最多6真实后继用于资格；每source前6合法入口，专家总≤12。不是事后筛选“真失败态”。
- 每专家≤240live/20006trial/10sweeps/480候选/450活动秒。至少6不同合格root且两个来源均有贡献，每段≥6真实动作且同步数据合法才训练。partial纠正监督不升级完整stable-hold示范资格。
- development IDs2306101700–2306101739，最多40个model-blind探测取前20合法不同初态；排训练、已知物理hash和池内重复，不看policy结局，不借确认池。池不足停止，不支付训练预算。
- 原384曝光＋96额外，Control23真实旧root回放，Candidate新root均衡；2seed×2臂各200语义updates，3600→3800，≤900attempts且每模型≤225。原encoder、H6、stats、mask和RNG/优化器语义不变。
- 80完整home回合＋4旧native870哨兵，主任务1000控制上限、15mm与5°同时首次成功。专家240采集帽不改变主任务horizon。

## 硬预算与资源

沿V3全部细项：≤85272live controls、240072trial controls、16267200substeps、13760live H6calls、2820conditioning、64resets、110restores、16backends、10encoder loads、85446显式观测对、900optimizer attempts。总活动15000秒；phase source900/expert5400/features1200/training1200/pool300/evaluation5400/retention600。未知尝试、资格、恢复、失败和保守预留均计费，不扩帽。

沿V3单anchor无损codec和空间保护：全周期规划23712788368bytes是条件估计；256MiB安全单元/原子写入余量＋512MiB残余地板不是未来压缩保证。启动前实测可用空间/GPU/owner/STOP；运行边界保留保护。空间不足不能删除历史、少存证据或依赖早成功；保护暂停/预算停止不计为策略0成功。

## 真实资格与一次测试暂停

首次source/expert通过实际CUDA、相机健康、native source-lookahead/trial/live断言再继续。技术不一致立即保留证据停止，不热改源码。单一worker持有运行写权，重GPU与渲染串行。

在早期实际source已有已提交工作、且仍未自然完成时，执行一次明确标记为本包测试的既有STOP→安全完整退出→同run恢复，核PID/创建时间、合同、已提交ID、预算/缓存/采样状态，无重复动作或重计。额外初始化与restore占原帽。若阶段过快结束，不重开；在仍未完成的合法阶段安排一次机会或报告NOT_EXERCISED。

只允许自动恢复这次有明确请求记录的测试暂停。用户再次STOP/暂停优先，不能自动解除；来源有歧义则保留暂停并报告。未知未提交物理/forward/trial继续按合同拒绝重放，不要求任意硬crash无损。anchor须在MANIFEST/派发前完整发布并在worker科学ledger前复验。

worker实际存在后附加一个既有research_wait观察器并复用其报告。等待由原生进程/观察器承担，不新增服务、定时任务或实时模型轮询。允许所有已注册阶段条件自动衔接，无需逐模型/阶段向用户或规划方询问。

## 解释与下一档数据预算

这轮是从旧两条恢复轨迹走向多个新来源的产率/可学性试点。记录每次专家成功/失败/耗尽、合格root数及来源贡献、实际控制/trial/时间/存储，并复用现有轨迹解释空间/阶段覆盖，不为此加采样或新标注框架。

Control任一seed<4/20为baseline-limited；两seed净成功各增≥2且两个候选已知哨兵均保留，只是开发资源信号。展示全部配对wins/losses/区间和失败，不宣称空间泛化、独立队列确认、广泛retention或等采集成本优势。

未来新增12→24→48合格root只是DATA_EXPANSION_STRATEGY中的规划例子，本包不自动追加。结果返回后由规划/网页按实际产率、质量、覆盖、计算曝光与学习收益选择下一新预算；无信号不追加同版dose/seed。固定200updates的阴性只限制本剂量，不证明数据扩展整体无效。

## 终态交付

科学结果报告保存reports/multiroot_correction_20261016/RESULT_REPORT.md；给规划端紧凑回执reports/l1_coordination_20261016/C005_RESULT.md：DONE/BLOCKED/STOPPED、执行digest、实际阶段/成本/分母、原始证据与保存数据审计、真实暂停恢复范围、worker/observer终态、具体失败解释和下一预算理由。发车成功不是终态，工程PASS不是学生学会。

仅真实阻塞、需要改变科学范围或用户STOP时提前回报；否则终态一次发送报告路径/SHA，不逐模型发空消息。更新唯一.ops/PROJECT.md及精确备份，保持所有者与科学/工程状态区分。规划端不写run/Git或夺取浏览器执行者职责。

本包不包含后续确认实验、论文公开/投稿、主线合并、真实机器人或付费资源。终态后等待依据结果形成的新决定，不借长期Goal扩大当前范围，也不将本包DONE视为长期目标完成。
