> SUPERSEDED UNRUN ADAPTATION: 最新用户已取消等待Smol及旧人为时间/CU限额；当前独立PUSHT-MIN-TRAIN保留ACT4微批累积，总4optimizer/16forward。以plans/pusht_min_train_20261021/CONTRACT.json和AUTHORIZATION.json为准。下文保留旧准备史，不是当前执行指令。

# 主线 ACT 最小训练闭环适配

当前新增合格数据0、模型加载0、训练forward0、真实optimizer更新0、模型checkpoint保存/恢复0、正式模型和闭环评测0。本文件与接口是适配交付，不是MINIMAL_TRAINING_LOOP_PASS，也不产生GPU或新采集权限。原未知CPU不接管、不停止，旧发车窗不重开。

依据统一MINIMAL_TRAINING_LOOP.md，先等Smol原owner完成实测，复用其最小runner、本地checkpoint、终态持久化和释放接口，只迁移下述ACT差异。不得据此再建立一套部署、续期、换机或观察框架。

## 已固定资产

- 环境复用现存linux_cp313 ACT归档：torch2.10.0+cu128、torchvision0.25.0+cu128、LeRobot0.4.4、NumPy2.2.6、FP32、无AMP；归档SHA与历史核验层级见EXISTING_ASSETS.json。旧B1单VM资格不是本线新MIN资格，不控制其旧实例。
- 构造复用portable_unit.vendor_act.make_model(seed7101,config,backbone)。INPUT_CASE.json固定真实1740B配置和46,830,571B ImageNetResNet18权重的SHA；整个ACT不是预训练老师权重。仅使用已有资产，不改架构、精度或strict加载策略。
- 数据复用实际合格root2036103000：113动作、114状态、228幅RGB224、绝对XY动作/5维state/16步窗口。固定anchors0/28/56/112，单批4、accumulation1；one-root统计和manifest字节SHA已冻结，仅用于工程验收。它不是正式24/96、base24统计或泛化证据。
- 生产读取入口为input_interface.open_input(dataset_root,case)。dataset_root由同VM当前显式路径提供，案例内只保存内容身份和相对资产名，不依赖旧VM绝对目录。底层仍是已实测Dataset/manifest消费者。

## 最小接口与必要差异

1. 先用固定配置严格构造ACT，记录实际target key/shape/dtype与trainable/frozen参数census。Smol的500键是Smol专属，不能假装ACT也有500键。冻结参数若实际为0就记0；已知固定buffer单独列明。
2. 需要的ACT-specific update接口是一批4、一次policy(batch)、一次backward、一次optimizer.step与适用scheduler.step，复用原模型/loss/AdamW/梯度裁剪配置；不在这次适配里另写trainer。现vendor_act.update每次做4微批，直接使用会把总training forward变16，违反统一最多4次，故不得不改就调用。工程batch4不改正式batch16。
3. 第一进程执行三次真实更新。第二步后仅产生一个完整本地恢复点local_step2.pt，再执行第三步形成参考。记录第三步实际输入SHA、有限loss/梯度、trainable变化和frozen保持，以及model/optimizer/scheduler/RNG/cursor指纹；参考结果用JSON指纹，不为形式多写一个完整恢复generation。
4. 第一进程退出后，同VM新进程构造同目标并用现state.restore严格恢复step2：模型strict=True、optimizer、scheduler、Python/NumPy/TorchCPU/CUDARNG、FixedBatchCursor状态、数据/配置/统计/环境身份、累计计数、scaler=None。只再执行第三步一次，与参考比较。逻辑step均3；实际两进程合计4optimizer更新、4training forward、16个工程窗口，不能因恢复step2将物理预算退款。
5. state.payload原先硬编码sampled_windows=step*16。本MIN用bind_checkpoint_accounting明确改为step*4，保留完整训练状态，不改正式状态函数。游标state/restore已提供；实际模型checkpoint保存和恢复尚未执行。
6. 原train_worker.qualify-start/resume是cut1/replay2、合计3更新，且逐generation文件系统提交，不能冒充新cut2/replay3、合计4更新验收。复用state.payload/save/restore/fingerprint等局部函数，整体driver与终态提交等待Smol实测后迁移。

## 比较与产物

同VM/同GPU/同确定性配置下，下一输入SHA和model/optimizer/scheduler/RNG/cursor采用精确指纹相等；FP32 loss候选容差0、elapsed排除。数值政策在未来新执行合同中冻结，不得见结果再放宽。没有真实GPU结果就不声称这些比较通过。

产物预先限定为local_step2.pt、参考/复算第三步小结果、census/输入/配置/统计/源码/环境身份与两进程日志。全部六项通过后，按统一方案做一次终态持久归档与独立读回，再释放准确实例；实际产生的恢复点保留。故障保全使用Smol已实测路径，不热改旧run。首次access仍须覆盖真实租期和收尾，不把排除续期压力测试等同于不需有效凭据。

## 当前完成与后继依赖

固定真实四锚点输入和游标保存step2/复算step3的CPU接口已运行，输入字节与游标完全一致；错误case和第四个逻辑batch被拒绝。该检查没有模型加载、forward、优化器或模型checkpoint，不替代真实训练闭环。14项未变检查及真实sample reader证据复用。

下一依赖是Smol实际MINIMAL_TRAINING_LOOP_PASS及其可复用runner/最终提交接口，不是新部署框架。收到后只处理ACT单forward/单batch、完整状态计数与具体模型资产差异，再由原owner与公共端冻结本线有限GPU范围。52/47不足正式24/96不妨碍工程小batch规划，但仍阻止正式数据准入；本次没有新租GPU、采集或自动训练授权。
