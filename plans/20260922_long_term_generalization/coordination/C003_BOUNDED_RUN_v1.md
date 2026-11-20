# C003/v1：多root纠正能力校准，完整有限执行周期

Planner：01a1429b-873c-7e61-972b-7734d16e0808。
唯一执行Owner：01a1425a-d16e-7612-a366-4d9ce6d6d060。
父决定：C002_DECISION_v1.md。权限来源：用户直接继续研究、三方自动协作要求及USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016；本任务书不独立赋权。

## 执行目标及唯一身份

实际完成一次有限的多root学生访问状态纠正数据包对照：固定新来源→有限专家尝试→数据门→model-blind开发池→H6特征→四端点匹配训练→80完整home评测和4已知哨兵→保存数据审计→科学报告。任一注册短缺/预算/技术停止均如实终结相应分支，不为凑完整矩阵追加预算。

接受的准备合同：plans/20261016_multiroot_correction/CONTRACT_PREPARED.json，digest35359faaa109e6abba7ab15120ba598b48be906f6f596928607ca50d946014f9。
目标新run：runs/multiroot_correction_20261016。首次launch用真实本文件路径，另生成CONTRACT_FROZEN及执行digest。不得修改本文件或冻结合同来迁就运行漂移；本包一经派发保持字节不变。

首次入口：`& operations/multiroot_correction/entry.ps1 -Action launch -Decision plans/20260922_long_term_generalization/coordination/C003_BOUNDED_RUN_v1.md`。执行前核对其实际参数/源码与准备证据。已存在相同运行时先核状态与owner，不能重复launch；已完成或失败关闭的run不重开。

## 固定范围，允许一次自动条件链

- train IDs2306101600–2306101623，总24root，每source seed12；固定72未终止入口＋最多6实际后继，每source前6合法入口、专家总≤12；不补root或更换切点。
- 专家每例≤240live/20006trial/10sweeps/480candidate attempts/450活动秒。至少6不同合格root且两个来源均贡献、每片段≥6动作才训练；partial监督不升级stable-hold完整示范资格。
- development IDs2306101700–2306101739，最多40盲探测取前20合法不重复；排训练和已知物理hash，未满20停止，不偷用确认池。
- 原384曝光＋96补充，Control23真实旧root回放，Candidate新纠正root均衡；四端点各200语义updates3600→3800，≤900attempts且每模型≤225。原encoder/H6/stats/mask/优化器和RNG语义不变。
- 80新home完整回合＋4旧native870哨兵，原1000上限、15mm与5°同时成功。不按loss选端点，不以短时位移替代成功。
- 整体≤85272live controls、240072trial controls、16267200substeps、13760live H6calls、2820conditioning、64resets、110restores、16backends、10encoder loads、85446显式观测对、15000累计活动秒。phase帽source900/expert5400/features1200/training1200/pool300/evaluation5400/retention600；按准备合同全部细项执行。资格、失败、恢复和保守预留仍占预算，不清账、不扩帽。

允许按上述条件自动衔接所有阶段，不逐模型向用户/规划端询问。没有数据门/池门通过就不训练。执行端自主处理运行观察、原始证据复算与报告；科学范围改变、需要改源码身份或资源不足则回报，不热修正在运行的代码。

## 首次真实运行与资源核验

1. 发车前核无冲突worker、保留STOP、实际GPU准入和磁盘。依据保存格式及有限工作量作保守存储估算，保留checkpoint/原子写入余量；若不够，不发车、不删历史、不缩减证据范围。资源查询失败不能当空闲。
2. 首次source/专家阶段使用已有运行断言检验CUDA接口、真实相机、native lookahead trial和trial/live数值一致性。失败即技术停止，保留收费与现场；不把无结果当0成功。
3. 在早期实际source阶段尚未自然结束时，允许且要求一次已有安全STOP→完整退出→明确同run恢复验证。使用原控制入口，不kill、不重置、不新增root；核对已提交ID、预算、RNG/缓存与进程创建时间。额外初始化/restore均占原帽；若执行过快无法安全实施，不为了验收重开已完成阶段，报告NOT_EXERCISED并在仍未完成的合法阶段选择一次同等有界机会。用户主动STOP优先，不能自动解除用户暂停。
4. 上述控制演练是本包明确授权的测试暂停，可在确认完整保存和原owner退出后恢复；只有这次测试暂停可自动恢复。无法区分暂停来源则不恢复并报告。
5. worker存在后附加一个既有research_wait观察器，复用其结果；不新建定时器、常驻模型或另一worker。未知未提交physics/forward/trial不重放。实际时间和资源随原账本累计。

## 判读、完成和下一事件

按合同报告所有尝试、完整分母和配对wins/losses/区间。Control任一seed<4/20为baseline-limited；每seed净多≥2且候选两个已知哨兵都保留，仅为HOME_DEVELOPMENT_RESOURCE_SIGNAL。区间跨零不称等效；无信号关闭本版，不加dose/seed。没有空间泛化、等采集成本优势、独立训练队列确认或新颖性结论。

结果与科学报告放在本run对应reports目录；给规划端的紧凑终态回执写reports/l1_coordination_20261016/C003_RESULT.md：DONE/BLOCKED/STOPPED、执行digest、实际成本、数据门/池门/训练/评测到哪、原始证据与独立保存核查、真实暂停恢复范围、当前worker/observer、下一预算理由和备份。不得把“发车成功”作为本包终态。

终态后向固定规划聊天一次回报C003/v1、报告路径/SHA和必须裁决的结果；未完成时只有真实阻塞/需改科学范围才提前回报，不逐模型发消息。执行端更新唯一.ops/PROJECT.md及精确备份；规划端不抢运行写权或浏览器owner。无新方向变化不自行再发网页咨询。

本包不包含下一轮样本、确认实验、论文发布或主线合并。完成后等待规划端根据真实结果给下一包；不能借长期Goal自动追加实验，也不能把该包完成当长期目标完成。
