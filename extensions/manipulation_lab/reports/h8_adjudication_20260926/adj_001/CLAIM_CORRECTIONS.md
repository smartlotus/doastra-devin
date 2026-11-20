# H8 主张更正（CLAIM CORRECTIONS）

日期：2026-09-26  
依据：`plans/20260926_h8_adjudication/NEXT_EXECUTION_PLAN.md` P0  
裁定包：`ADJUDICATION.json` + `CANDIDATE_LEDGER.json`（同目录，raw 工件重算）  
历史文件处理：`experiment_007/RESULT.md`、`DECISION_LOG.json`、预注册**原样保留不修改**；本文件与裁定包为补充审计，新引用以本文件为准。

## 更正一：主终点未达成（推翻"主门通过 / L1-C 达成"表述）

原 `RESULT.md` 声称"主门通过（2/2）——L1-C 达成"。**裁定：不成立。**

- 原预注册主门 = **交付恰好 3 个模型且三者全部通过 validation dx 门**；并明文规定"六个候选中学习种子少于 3"属失败分支、禁止追加候选池。
- 实际：6 候选 = 1 基础设施退出（879201，未达筛选点）+ 3 筛除 + 2 交付。交付数 2 < 3 → **`primary_endpoint_met = false`，`scientific_status = preregistered_target_not_met`**。
- 交付的 2 个模型的正面指标（validation 0.306/0.888、test 0.287/0.825 均过 0.25/0.75；lifted 各 2/4）**如实保留**，但它们是**条件通过率**（分母为被选择的 2 个，不是 6 候选的交付产出），不等于策略总体可靠率，也不能把分母事后从 3 改为 2。

## 更正二："5/5 样本外判别正确"缺乏完备终点标签

原 RESULT 与 RESEARCH_PROGRAM 写"规则 P 样本外判别 5/5"。**裁定：表述无效。**

- 3 个被筛除种子（879211/879231/879241）只训练到 1000 updates，**其 10000-update 终点从未观测**——短期 validation 高原不是最终失败的真值。
- 正类定义应为"续跑且最终达门"：续跑者最终失败才是 false positive；被弃者的反事实结局为 `unobserved_counterfactual`。
- 可支持的表述仅为：规则 P 在 5 个种子上的筛选判定与 1k 处 validation 轨迹一致（3 弃 2 续）；其**完整敏感性/特异性尚不可识别**。

## 更正三：主评价分区是 validation，test 为补充

原 RESULT 以 test 分区 2/2 作为主证据标题。**裁定：预注册主要评价分区为 validation。** 两模型 validation（0.3062/0.8875）与 test（0.2870/0.8252）恰好都过门，但两分区的差异必须呈现，不得因结果一致而省略口径。test 已在 C7/本队列多次读取，**不能称 fresh test，也不构成新的独立确认**。

## 更正四：诊断链断裂已确认并修复（不追溯改写）

DECISION_LOG 末次 arm_verdict 记录 `diag_ok=false、dx_test_amp=null`（驱动诊断调用 bug），而 RESULT 写 test 2/2——诊断系驱动完成后由执行者手工补跑，**当时无可追溯补完链**。本裁定包已重建该链：`TEACHER_DIAG_seed*.json` 的生成来源、checkpoint 收据 hash（879221/879251 的 step_010000 收据均匹配）与分区口径已入 `CANDIDATE_LEDGER.json`。历史 log 原样保留。

## 更正五：879201 显式记录，不静默移出

879201（BUDGET_OVERRUN @910 updates，21492.6s 活跃）为**基础设施退出**，未达筛选点、窗口均值 `unknown`（step_001000 不存在，不凑值）。它仍是候选池一员，计入 `infrastructure_aborts = 1`；不影响"规则 P 因果有效性"的判断，也不允许反事实当作第三交付。

## 更正六：术语修正

- "false negative" 用法错误：预注册正类 = "续跑且最终达门"；续跑者最终失败为 **false positive**，被弃者结局为 unobserved。
- "重启策略把抽签变成可靠交付 / L1-C 达成"：**撤回**。可支持的表述：操作层面完成了 2 个条件通过模型；策略级可靠率（含全部候选成本）属未验证命题，其检验设计见 `NEXT_EXPERIMENT_PROPOSAL.md`。

## 保留的有效结论（不被本更正推翻）

- 曝光阶梯的原始测量（同一前缀种子序列 0.12%→62.08%）与其"发现"定性
- C7 独立确认阴性（1/3）原判
- validation-L1 模态分离的观察（6 seeds 零重叠）——作为**观察**保留，不作为已验证的预测规则
- 周期 validation 记录工具化与其测试
