# 计划优化记录

## 目标

把 `plans/20260923_sampling_validation/NEXT_STAGE_PLAN.md` 从分析提案改成可审计的阶段计划：明确哪些工作已经落地，哪些结果仍未知，哪些资源条件阻止P4启动。

## 本次收紧的内容

1. **区分首稿状态与当前执行状态。** 首稿“只生成计划、没有改代码或测试”的说明保留为历史事实；当前状态以执行修订记录和本目录的证据为准。S0–S3已完成，S4–S7未完成。
2. **校正证据口径。** 明确 `PHASE_AXIS.csv` 是逐episode数据而非全局聚合；新增的episode级和样本加权汇总分别保留；说明前序18项测试实际包含4次CPU优化更新和一个不渲染MuJoCo检查。
3. **明确subset只服务开发对照。** 两个臂都引用同一固定train episode和原40条train统计量；训练只验证train/validation分区，test数组不会打开。Subset摘要会重新对照数据bundle和action缓存校验。
4. **把采样合同写完整。** 固定移动候选窗口、阈值、Bernoulli分支及其实际含义；旧uniform保留相同的episode/frame RNG调用序列；新sampler使用单独seed并在checkpoint中保存状态及逐update trace。
5. **种子保持候选态。** 85201/85202/85203只是P4候选值；待资源条件满足、关联seed审计完成并生成独立冻结规格后，才可冻结。已用于CPU恢复夹具的85101/85102明确排除。当前 `EXPERIMENT_SPEC.json` 是不可变resource-blocked草稿，后续冻结时另写版本。
6. **拆开代码验收与实验验收。** S3的逻辑/恢复测试通过不等于P4已经运行，更不等于动作拟合改善、闭环学会或泛化成立。P4资源门仍未通过；不读N9状态、锁、STOP或进程。
7. **给重入Agent可执行的短命令。** 从PROJECT根目录在PowerShell运行 `& .\extensions\manipulation_lab\scripts\run.ps1 test-learning --% -p test_sampling.py`；`--%`用于把unittest的`-p`原样传入脚本。Subset生成脚本通过 `scripts/build_sampling_subset.py` 提供真实入口。P4命令要等规格冻结后再写入实验记录，不预先伪装成已经可执行的发车命令。

## 未改变的研究设计

两臂唯一计划变量仍是合法chunk起点的分布：uniform与motion-balanced。模型、初始化、优化器、原训练统计量、动作/观测定义、loss、更新预算和天然分布评价规则均保持一致。不能根据中途结果调整阈值、分支概率、episode、seed或预算；不通过失败arm重跑来挑选有利结果。

## 阶段状态

| 阶段 | 状态 | 证据/限制 |
|---|---|---|
| S0–S1 | 完成 | `BASELINE.json`、`EVIDENCE_RECONCILIATION.md`、phase CSV |
| S2 | 完成 | sampler、subset合同、恢复身份和trace实现；见代码及定向测试 |
| S3 | 完成 | 见 `TEST_EVIDENCE.md` |
| S4 | 草稿已备、资源门阻塞 | `EXPERIMENT_SPEC.json` 记录候选值；仍需资源许可/验证和seed审计，不能启动 |
| S5–S7 | 未运行 | 没有P4对照、闭环或科学结论 |
