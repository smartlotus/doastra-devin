# 科研项目计划书 B：生成式机器人策略评测中的批处理依赖与可复现协议

English working title: **Does the Batch Change the Verdict? Separating Random-Stream Assignment from Numerical Effects in Generative Robot Policy Evaluation**

协议编号：ALT-B-v1。日期：2026-09-22。状态：DESIGN_ONLY。结合[共同执行合同](EXECUTOR_CONTRACT.md)、[机器可读规格](EXECUTION_SPEC.json)执行。本文不授权模型运行、正式launch或修改N9协议。

## 1. 问题定义与研究价值

同一checkpoint、同一reset和看似相同的推理seed，在改变episode批大小或slot顺序后，动作、最终结果及两个策略间的配对差是否仍一致？若不一致，变化来自随机噪声分配、浮点批处理、还是二者经闭环动力学放大？

这是**实验测量与可复现性研究**。它不要求空间泛化改善，不训练新策略，也不预设现有N6–N8结论错误。当前固定B=10、固定成员和代码身份的结果可以是有效的协议条件下测量；它们不必在任意批调度下逐轨迹相同。

新贡献候选：给生成式机器人闭环评测定义可检验的随机身份合同，分离两类批依赖，并量化配对比较精度和实际吞吐的代价。单纯把global seed改成per-episode generator不足以构成科研贡献。

## 2. 科学依据与近邻边界

- Diffusion Policy原论文建立生成式动作采样与闭环执行背景。
- PEGASUS早已利用受控随机数进行策略比较；共同随机数不是本课题发明。
- Agarwal等的NeurIPS 2021评测研究说明有限训练重复需要显式报告不确定性，不能靠大量episode掩盖模型数少。
- PyTorch和Diffusers官方文档说明种子、生成器状态和数值确定性之间的区别；Thinking Machines的原始技术文章已研究LLM批不变性，属于相邻系统工作，不是机器人结论。
- 本地旧`.runtime/n6c_ab_b1`与`n6c_ab_b3`各有6次开发评测的PASS和计时，说明B=1/3已有工程预演；本课题不能称“第一次验证批处理”。这些开发结果不作为新的独立确认。

来源、阅读深度和待排除的近邻见[文献表](LITERATURE_AND_NOVELTY.md)。目前没有足够依据说“没人做过”；最接近的空白是闭环机器人、显式噪声匹配、调度不变性与配对效应精度的联合控制实验。

## 3. 已确认的本地机制与未知项

`scripts/n6c_batched_eval.py`的`run_batch`取`min(job['inference_seed'])`，随后设置Python、NumPy、Torch和CUDA随机种子。整个batch共享随机流，结束的slot仍输入最后观测，直到全批结束。

因此，job里的`inference_seed=1000000+reset_seed`只是字段规则，不表示每个episode实际拥有独立随机流。固定一批内反转slot，即使最小seed不变，也可能改变分配到各episode的噪声；改变batch大小还可能改变随机张量形状和数值运算。

**尚未实测**：动作会变化多少、结果是否翻转、收益排序是否受影响、per-episode噪声方案能消除多少变化，以及其额外成本。现有NPZ没有保存全噪声或RGB/完整模拟状态，不能把旧trace回放当成新受控实验。

## 4. 固定模型与输入白名单

正式最小矩阵固定两个Diffusion checkpoint，按种子编号取前两个，不按表现挑选：

1. `runs/n8b_replicate_4000u_b10/train_b_d24_4301_r4000/checkpoints/step_004000`
2. `runs/n8b_replicate_4000u_b10/train_b_d24_4302_r4000/checkpoints/step_004000`

仅home，固定处理器、观测历史、动作执行长度、DDPM调度器与降噪步数，不减少采样步数来满足预算。读取checkpoint配置、处理器和现有验收记录；不得修改权重或全局LeRobot源码。版本和随机调用路径要在执行前记录，当前文献中的最新框架API不能直接当成本地安装版本。

只读来源包括上述模型、原评估器及其必需模块、N8对应eval的manifest/jobs/elapsed、旧B=1/3开发report。旧数据只用于背景与成本估计，正式样本来自冻结的新reset和推理重复。

## 5. 两种随机协议的精确定义

| ID | 行为 | 目的 |
|---|---|---|
| legacy_shared | 保留现评估器共享流语义；记录每批种子、全slot和调用顺序 | 当前协议的对照，不能暗中修复它 |
| episode_keyed | 随机噪声由episode逻辑身份与具体采样位置生成，与slot、批大小和其他episode完成时间无关 | 候选评测协议，保持每个episode的目标采样分布 |

episode_keyed噪声key固定为 `(protocol_noise_namespace, reset_seed, inference_repeat, chunk_index, denoising_step, draw_kind)`。SHA256稳定编码，使用固定字节序的整数/字符串序列，禁止Python内置hash。`draw_kind`必须区分初始动作噪声与每一步scheduler随机增量等；只匹配初始噪声不算完成。

不同checkpoint在本研究的配对比较中**有意使用相同噪声计划**，所以噪声key不含checkpoint_hash；job身份必须包含checkpoint_hash和noise_plan_hash。不同重复r=0,1,2使用互不相同的噪声。跨模型配对要求动作形状、scheduler步数和采样位置对应；不满足则暂停配对分支，不能循环截断噪声凑形状。

为分离数值差异，开发期生成每episode/每调用明确的噪声张量并保存摘要，确保batch各slot得到相同字节。可以在项目本地适配层使用本地版本支持的generator或显式噪声接口；必须覆盖所有随机draw，不能通过进程级monkeypatch改变同时运行的代码。若上游接口无法注入，允许在新目录实现窄采样适配器并对照原单例分布和运算；禁止直接编辑外部LeRobot安装。

episode_keyed只规范随机输入，不保证不同batch形状下网络浮点结果完全相同。剩余差异归入数值/内核研究，不靠扩大allclose容差隐藏。

## 6. 阶段B0：两小时以内的机制筛查

只有得到本项目的开发推理/预演授权后才运行GPU部分；CPU代码审查可先做。

固定两个上述checkpoint、10个开发reset、两次重复噪声、B=1/5/10、两种slot顺序、两种随机协议、两次精确重放：`2×10×2×3×2×2×2=960`个请求等价动作chunk输出，**不是960个完整episode**。

先从开发reset生成同一批观测快照和处理后张量。首次chunk是主微测试；scheduler各随机步骤均审计，另用合成观测序列检查多chunk队列和RNG索引，不把旧NPZ当RGB来源。

对legacy的种子完全按其实际规则记录；对episode_keyed逐slot验证全部noise digest。比较相同输入在相同批配置下重放、改变slot、改变batch大小后的输出。

记录：noise摘要一致率、动作逐元素bitwise相等率、最大绝对/相对差、解归一化动作偏差的米单位、同步后的推理耗时。1e-6米仅作为预先约定的数值报告参考线，不是安全阈值，也不用于把差异改记为零；同时报告原值与1e-7/1e-5米的敏感性。

技术通过门：随机draw清单完整；相同episode_keyed key产生相同noise字节；不同repeat不同；相同配置重入能复现noise和队列；无训练模式/dropout意外开启；legacy对照与原实现相同配置结果一致。发现物理状态/reset错位先修合同，不进行“科学比较”。

如果微实验在所有预定通道均没有超出精确重放基线的差异，或全文审计已否定剩余研究价值，B可停在工程说明。仅发现噪声换slot时尚不知道闭环影响，必须明确这种不确定性，不能从单chunk变化直接宣称成功率翻转。

## 7. 阶段B1：冻结的最小闭环矩阵

正式launch需要另行明确授权。完整矩阵如下，不能观察结果后换checkpoint或补种子：

| 维度 | 固定水平 | 数量 |
|---|---|---:|
| checkpoint | 4301、4302，均4000更新 | 2 |
| reset | 经审计的新连续40个home reset | 40 |
| 推理重复 | r=0,1,2 | 3 |
| 随机协议 | legacy_shared、episode_keyed | 2 |
| slot布局 | 正序、每个固定10人批内逆序 | 2 |
| 合计 | `2×40×3×2×2` | **960 episodes** |

全矩阵B=10，4个固定batch。正/逆布局保持相同成员和相同最小seed，因此主干预隔离slot分配，不把改变分组混进去。B=1/5只在B0研究动作层；不能声称本轮完成了闭环batch-size扫参。

legacy批种子定义为`1000000 + min_reset + 10000000*r`，r=0兼容原规则；保持batch中结束slot占位。episode_keyed也不压缩剩余slot，防止把计算优化混进随机协议对照。每次episode上限1000步，成功判据与初始成功排除沿用原协议。

执行排序固定为checkpoint编号、repeat、随机协议、layout升序；各批reset升序。每个组合是4个完整batch，共96个batch任务。进程恢复以完整batch为原子提交；中断批保留片段和失败receipt，在原成员/slot/noise计划上重新执行，不把剩余episode拼新批。时间预算包含失败尝试，不清零。

新seed窗口不在文档里假称可用。预检只扫描项目配置/job manifest/专家来源索引，排除80000/86000/90900/91000系列及其他已用窗口；从候选92000开始找第一个连续40个未用reset，开发10个和正式40个必须不重叠。实际数字写入冻结协议后不得按结果替换。

## 8. 估计对象与统计单位

主要终点是同checkpoint、reset、repeat、协议下，正/逆slot是否产生不同终局成功：`D = 1[Y_forward != Y_reverse]`。报告两协议各自D均值，以及`D_legacy - D_keyed`的配对差；这个比较不要求某个策略成功率很高。

连续次要终点：共同观测步处的物体/末端偏差、最终距离/角误差差异、前100步动作差异。不同终止长度不补假动作、不把自然终止后差异填零；额外报告可比较前缀长度。

两个checkpoint的效应比较为每协议/layout/repeat的成功率差`p4302-p4301`。分别展示符号、配对增益/损失和区间；重复只有3个，排序变化仅作描述，不拟合可靠的排名翻转概率，不把“没翻转”当等效。

分清三种变异：固定reset下推理重复；固定模型下reset差异；两个指定checkpoint差异。只有2个模型，不估架构家族变异或优化seed总体分布。4个共享随机流batch不能当40×3个完全独立样本。

区间用4个原batch为组的配对bootstrap，2,000次、分析seed20260922，保留模型、两协议、两layout与3个repeat整组关联。4组精度很有限；原始计数、每批结果和逐模型结果优先于显著性。独立episode Wilson区间最多作为明确标注假设的敏感性补充。

共同随机数的理论动机是`Var(X-Y)=Var(X)+Var(Y)-2Cov(X,Y)`。协方差为正才可能降方差；不预设总有收益。本轮3次重复不足以精确比较估计量方差，只报告样本协方差和探索性成本/精度关系。若要证明稳定的方差降低，另立更多推理重复的新协议，不能在本矩阵后按结果任意增加重复。

**分布偏差与逐样本不可复现不同。** 换slot后一次结果不同不证明成功率估计有偏；episode_keyed保持边际噪声分布也不代表提高真实策略能力。论文必须保留这两个区别。

## 9. 成本与候选方法的验收线

已有home Diffusion B=10锚点约33.58秒/episode，960次外推8.95小时；保守38.1秒约10.16小时，episode_keyed开销未知。正式活跃GPU占用预算20小时，每10人batch上限20分钟；B0上限2小时，B3状态预演及有限技术复验上限2小时，整个研究GPU预算24小时。一个GPU worker，所有渲染串行。

正式freeze前必须有真实短状态预演：固定4301 checkpoint、20个独立开发reset、两种随机协议、仅正序布局，共40次episode/4批；在一个20次cell完成第一批但第二批未完成时通过STOP暂停，再按同路径恢复。核对先前完成记录hash不变、原batch/slot/noise身份不变、最终40个唯一key、累计活跃预算不清零。技术失败最多额外重试1个原10人批且计入同一2小时预算；其他预定工作不自动扩容。这些是开发数据，不加入正式960次结果。

预演后若按实际较慢协议推算将超20小时，**在冻结前返回预算不满足**，不自动删repeat、降采样步数或更换模型。冻结后触及上限用STOP安全停，partial保留，不扩预算。

成本记录来自节点/批墙钟与进程活跃计时，不能加总episode的`wall_s`，因为现代码把批耗时重复写入各episode。主指标为完成episode/活跃小时、完整batch时长、GPU内存峰值；若无可靠功率采样，不称节能。

episode_keyed作为工程默认候选的目标：全部噪声身份测试通过，且实测吞吐损失不超过20%。20%是本项目设计容忍度，不是文献定律；超过仍可作为科研负结果，但不推荐默认部署。研究成功不要求所有成功翻转消失：需要能解释随机和数值来源，并报告闭环是否放大。

磁盘预检以B0/已有trace平均字节外推`960×每episode记录及trace字节×1.2`，加少量快照与noise摘要；工作目录软上限5GB。全量noise tape只用于B0短微实验，正式阶段优先hash和可重建key，不保存每步大张量。

## 10. 文件级开发合同

拟新增 `research/alternatives/stochastic_evaluation/`，当前未实现：

| 文件 | 单一职责 |
|---|---|
| `protocol.json` | 矩阵、预算、版本、NO_LAUNCH状态 |
| `noise_plan.py` | 稳定key、独立draw、逐episode噪声分配与摘要 |
| `sampler_adapter.py` | 本地版本的窄采样适配；不改模型权重/上游安装 |
| `snapshot_probe.py` | B0观测快照和batch/slot动作比较 |
| `runner.py` | B1新job身份、96个原子batch、STOP/恢复/活跃预算 |
| `analyze.py` | 正逆布局配对、翻转表、噪声一致性和成本 |
| `report.py` | 英文图表、结论边界、partial/final区分 |
| `cli.py`、`tests/` | 子命令与契约验证 |

必须测试：反转slot不改变episode_keyed噪声；变化repeat改变噪声；每个DDPM随机调用被覆盖；hash编码跨进程稳定；终止slot不影响其他episode逻辑chunk索引；单例与批量噪声一致；相同版本/同配置重放；更改checkpoint/processor/采样器改变job身份；暂停中途不会重组batch；部分文件不能伪造PASS；总活跃预算恢复不清零；time聚合不会按B重复计费。

数值容差测试区分“noise必须完全相等”和“输出必须报告误差”，不得用宽容差让科学问题被测试吞掉。legacy回归只在开发新目录运行，不重写旧节点。

新输出 `runs/alternative_b/<freeze_digest>/` 和 `reports/alternative_b/<freeze_digest>/<analysis_id>/`。必须有 `FROZEN_PROTOCOL.json, INPUT_HASHES.json, RNG_DRAW_AUDIT.json, NOISE_PLAN.json, BATCH_MEMBERSHIP.json, JOBS.json, episodes/, traces/, BATCH_COMPLETENESS.csv, SLOT_CONCORDANCE.csv, PAIRWISE_EFFECTS.csv, TIMING.csv, METHODS.md, LIMITATIONS.md, VERIFICATION.json`。

正式job主键包含协议hash、checkpoint/processor hash、reset、repeat、random_protocol、layout、batch_membership_hash、step_limit、源码身份。noise计划不含checkpoint用于共同随机数，不意味着job身份也能省略checkpoint。

## 11. 人力与止损

第1–2天：近邻全文复核、本地随机draw路径审计；第3–6天：本地适配器/微测试/证据schema；第7–9天：状态机、STOP/恢复和受控预演；第10–12天：授权后的正式矩阵与分析；第13–18天：独立复算、英文材料和限制说明。单Agent推进；阶段是依赖顺序，不隐含并行授权。

退出条件：无法在不改全局环境/冻结代码的情况下注入噪声；配对模型的采样语义不可匹配；两小时微实验表明只有已知常识而缺少可发表问题；预算预测不满足；结果只是本地bug修复且不能形成明确测量教训。各项均保留可用的工程产物，不擅自扩大为新模型、新任务或实机。

如果结果为“逐轨迹会变，但成功率差在当前精度下稳定”，这是有价值的边界结果；不能改成“原实验无效”。如果结果为“噪声匹配仍有数值漂移”，后续可讨论稳定内核，但本计划不授权重写CUDA。单环境证据优先定位为可复现方法/系统测量报告，不保证通用方法论文等级。
