# P2 单一 state-input ablation：待冻结开发提案

状态：PROPOSAL_ONLY；没有开始训练、仿真或评测。本提案只用于当前用户新计划，不恢复任何旧 run。先审议根集合／空间窗口资格、统计规则、运行与资源边界，再生成 `P2_CONTRACT.json`。

## 唯一比较与不变量

FULL 和 MASK 都从相同 ACT 初始化、同一精确 FTE 24/4 演示、同一训练统计、当前帧双 RGB224、二维绝对 XY、预测 16／执行 6、原成功条件开始。两组唯一代码差异是归一化后五维 state 是否为零。对每一优化种子，FULL/MASK 保存同一初始化 tensor 摘要及同一采样流，训练同样 5,000 更新，microbatch4、accumulate4、梯度裁剪10、原两组 AdamW 与 scheduler。候选端点固定最终步，不选 validation best。

种子沿用现有 ACT 配方预先登记的 7101、7102；拟做 2 seeds×2 arms=4 个重新匹配训练。旧 ACT 成绩不能替代本次 FULL；如复用历史权重初始化，必须逐 tensor 证明是本次共同的 step0 而非训练端点。两组归一化统计均来自相同 5,746 个训练执行行，无新增示范、privileged 输入、强化学习、增强或 dropout。

## 开发 roots 与空间条件的拟议绑定

不自选新 root，也不使用旧计划中尚未全局保留的 124000/128000 窗口。拟直接使用原已登记并打开的 readout 开发集的**全部 20 个** roots，完整来源为 `reports/readout_endpoint_eval_rebuild_20261017/MODEL_ROOT_RESULTS.csv`；按排序去重导入，不根据任何 FULL/MASK 新结果删选。

ID 为 home；OOD 为现有长期计划预先定义的 target_x_m030、target_x_p030、target_y_m030、target_y_p030。训练目标覆盖 ±20mm，这里的 ±30mm 是明确更外侧的位置窗口。原 20 roots 曾用于 FTE 开发，不能称为新根或独立确认；新模型×新空间组合须在运行前明确登记，不从旧 home-only 合同自动继承资格。x/y 只能称两组空间窗口，不能冒充两个独立数据来源。

拟定最终评测为 20 roots×5 条件×2 seeds×2 arms=400 单元，各最多 1,000 控制。每个 root/condition 的 FULL/MASK 使用同一物理初态与推理随机流。initial success 在任何神经查询之前判无效，原 ID 保留、不替换，整体注册比较记 INCOMPLETE，不能改成剩余 root 的确认结果。

## 拟议前瞻统计门

先在同一 root 对 FULL/MASK 计算差，再对四个 OOD 方向及两个 seed 等权平均。bootstrap 对 20 个 root 整体重采样，保留同 root 所有方向／seed／arm 关联，10,000 次、固定统计 seed 18102061，报告 paired95%区间，不把方向或训练 seed 当独立的额外 roots。

拟晋级必须同时满足：ID 平均差 ≥−5pp，两个 seed 各自 ID 差 ≥−5pp；OOD 平均差 ≥+10pp，root-cluster bootstrap 下界 >0；两个 seed 的 OOD 差均 >0，x/y 两空间窗口的均值差均 >0；逐一去掉每个 root 后 OOD 净差仍 >0。全部 400 单元有效且身份／数据／数值检查通过。门是开发筛查，不是充分功效的独立确认。

若“非单一来源驱动”必须解释成两个独立训练数据来源，则当前 24/4 单来源不满足；不得偷换为 x/y，先明确这一范围是否使 P2_BLOCKED。P3 必须用未用于开发调参的独立 roots，至少两个明确空间窗口；其具体名单与确认统计在 P2 结果后按用户计划冻结，不能挪用已开开发 roots。

## 运行、资源与停止边界

正式 cap 在冻结前依据原 ACT 训练／评测账本确定，当前不是获准发车预算。拟持久化上限 8GiB，另保留 4GiB 磁盘地板；只保留共享初始权重、各臂末两份完整恢复点和固定最终推理权重，避免四臂的全部历史 checkpoint 膨胀。读取历史证据不能证明当前空间已经准入，实际发车前再查。

需要独立 worker、现有 `scripts/run.ps1` 路由、具名 BAT、只读监控、单 GPU/render 锁，及逐更新边界 full-state（model/optimizer/scheduler/allRNG/sampler/预算）暂停恢复。安全边界与完成去重须实测，不把五项 masker 单测冒充运行资格。所有初始化／工程预演／训练／诊断／评测／渲染成本计入有限新合同，旧负结果成本保留。

任何 identity drift、nonfinite、OOM、未登记输入、错误 mask、preprocess/action/success 差异、预算耗尽均停止。新证据不支持原门时关闭该版本，不加 seed、更新、root、模块或事后 dropout 救分。论文扩写仅在计划 P2/P3/P4 通过后进行。
