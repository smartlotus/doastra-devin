# C002/v1：实现多root纠正比较的最小完整准备

执行Owner：01a1425a-d16e-7612-a366-4d9ce6d6d060；Planner：01a1429b-873c-7e61-972b-7734d16e0808。
父决定：C001_DECISION_v1.md；父报告：reports/l1_coordination_20261016/EXECUTOR_FEASIBILITY.md。
状态：已派发工作包的设计；实际运行状态仍由原worker负责。用户已授权执行对话继续研究，本工作包限定为准备与实施，**不含正式新采集/训练/评测发车**。

## 目标和范围

实现三项真实缺口：3600来源/3800最终端点适配，多root真实native来源与同步专家片段，分root额外曝光接入既有配对训练/完整评测。复用现有模块、BAT/只读TUI、STOP/checkpoint、独立worker/observer，禁止重建平台或重跑关闭run。

只修改本轮专属research/operations/tests/plan/report及必要scripts/run.ps1路由；共享模块改动需说明直接必要性并验证未破坏历史解释。执行端保留唯一.ops/PROJECT.md、Git写入权。规划端规范/coordination任务文件不修改；发现计划错漏以报告提出。

## 固定设计

采用C001_DECISION全部四项裁决。新train2306101600–2306101623（每源seed12）；dev最多2306101700–2306101739前20合法，不补抽。冻结前再核输入与登记，新增碰撞则报告，不能悄悄换窗口。保留原encoder/H6/1000主horizon/15mm与5°联合判据、原stats及候选/Control匹配曝光。

预算按C001报告全表绑定：24source/12expert；1872source controls/312calls；2880expert live/240072trial；2820conditioning；4×200updates/≤900attempts；80主评测≤80000controls/13360calls；4retention≤520controls/88calls；整体≤85272live、16267200substeps、13760live calls、64resets/110restores/16backends/10encoder loads、15000累计活动秒。所有重复/资格/恢复/失败尝试计入；未知物理工作拒绝重放。若具体实现发现帽内无法覆盖必要开销，应在发车前报告真实缺口，不能扩大。

科学读法：专家≥6不同root且两源seed有贡献才训练；80回合完整配对，Control任一seed<4/20标baseline-limited；每seed净多≥2成功且已知哨兵无新增失败仅为开发资源信号，需区间与损失案例，非确认。无信号关闭版本，不增dose/seed。空间泛化与等采集成本主张尚未测试。

## 必需验证与避免无效工程

- 端点实际optimizer步、原四采样流、两臂新增流与固定最终权重规则；不重建不匹配的初始化。
- 72入口选择不依赖未来结果；最多6后继的提前成功合法长度；历史native trial资格仍可追踪，不伪造完整6步。
- 相机/历史/实际动作/标签及有效lane保持一致；同步采集不另跑一轮事后补图；短片段不凑H6。
- 工作单元计费、未知尝试保守处理、完整提交跳过、受影响STOP/恢复语义和只读TUI。只测改变部分，复用未变验收。
- 用CPU/隔离夹具和静态准备核对开展本包验证；它们不证明真实GPU/物理E2E。不要为此另造新仿真实验。准备报告明确哪些能力将在正式新合同首个有界阶段验证。
- 根交接与必要入口链接协作规范；修正CURRENT_MILESTONES的C3标签前保存原审阅字节及SHA，不覆盖历史网页答复或其原manifest。

## 交付与回报

报告：reports/l1_coordination_20261016/C002_PREPARATION.md，通常约1500中文字＋必要表格/证据路径。列新合同路径/digest、输入及源码身份、改动、验证命令/退出码、各stage计费、真实未覆盖、下一次唯一发车入口、备份身份。若不足以冻结，给明确缺项，不写ready。

终态DONE / BLOCKED / STOPPED之一；只发送一次C002/v1＋报告路径＋关键差异给规划对话。没有新工作包时结束该方向推理，不用空消息互相唤醒，不擅自修改Goal生命周期或将长期目标标complete。普通实现取舍不用回问；科学范围/预算/判据需要变化才回规划方。

规划方核对准备证据后可派一个完整有界运行包，不逐模型/阶段重审。若无新方向变化，复用已有网页方向审议，不新开网页任务。首轮三方协作规范的审议已完成。

## 本轮规划文件备份

规划方会提供coordination/PLANNER_BACKUP_MANIFEST.json，执行端在串行Git窗口合并其精确文件与本任务已验证变化备份；不能git add全部工作区。规划方不并发操作Git。接收manifest后重新核SHA，文件有合法更新则记录最终版本，不盲推旧清单。
