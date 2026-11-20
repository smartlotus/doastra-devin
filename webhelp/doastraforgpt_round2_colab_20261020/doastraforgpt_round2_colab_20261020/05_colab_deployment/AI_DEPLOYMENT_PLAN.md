# 本机与 Colab 部署方案｜AI 执行书

版本：2026-10-20。当前交付状态 PLAN_ONLY；附属环境预检 Notebook 可以运行，以下 round2 模块/命令均为拟新增接口，远程 doastraforgpt 尚未由本次审查修改。本文件不授予与实时用户指令冲突的权限；已有用户授权范围内的实现无需重复请求确认，但不能将文档视为新增付费购买或对外发布授权。

## 0. 接手约束

- 先读当前项目现状和每线 STATUS，再重读实际源文件；HEAD 相同不代表 dirty 工作树未变化。
- 历史 run/FAIL/UNKNOWN/旧合同不可变；新平台、新剂量使用新 run family 和 contract。
- 不续跑已经封口的 v3、s029、B1 红组件或 Can Windows 路线，不用新名字包装相同无进展的重试。
- 本机已有 ACT 完整恢复证明不是“缺模型优化器状态”；当前任务是迁移身份、实际工作执行和外部持久提交。
- 所有预算来自实测字段，UNKNOWN 不填成0。设备/额度未测前不能宣称保证能跑六模型。
- 主线优先；一名作业所有者、一个前台训练进程。不要把多AI协作变成多个竞争同一GPU的worker。

## 1. 目标文件结构与接口（需要实现）

~~~text
research/round2_portable/
  manifest.py
  export_bundle.py
  verify_bundle.py
  environment.py
  dataset_adapter.py
  train_worker.py
  checkpoint_store.py
  result_import.py
  analyze.py
notebooks/round2_colab.ipynb
configs/round2/<line>/<contract_id>.json
~~~

CLI 目标：

~~~text
python -m research.round2_portable.export_bundle --contract <json> --output <tar>
python -m research.round2_portable.verify_bundle --manifest <json> --root <path>
python -m research.round2_portable.train_worker --manifest <json> --model-id <id> --mode train
python -m research.round2_portable.train_worker --manifest <json> --model-id <id> --mode resume --checkpoint <committed-json>
python -m research.round2_portable.result_import --manifest <json> --results <dir> --destination <new-run-dir>
~~~

这些命令不能在模块尚未实现时写为 READY；Notebook 的执行入口须检查模块存在、版本和帮助参数。

## 2. 最小 manifest 数据模型

~~~json
{
  "schema": "doastra.round2.portable.v1",
  "status": "DRAFT",
  "line_id": "mainline_pusht",
  "contract_id": null,
  "source_snapshot": {
    "git_head": "cd803fc62",
    "dirty_inventory_sha256": null,
    "files": []
  },
  "data": {
    "source_contract": null,
    "attempt_registry_sha256": null,
    "large_episode_ids": [],
    "small_episode_ids": [],
    "qualified_roots": [],
    "excluded": [],
    "split_manifest_sha256": null,
    "normalization_fit_ids": [],
    "normalization_sha256": null
  },
  "assets": [],
  "path_map": [],
  "runtime": {
    "python": null,
    "platform_fingerprint": null,
    "dependency_lock_sha256": null,
    "torch_source": null,
    "lerobot_source_sha256": null,
    "cuda": null,
    "gpu": null,
    "precision": "fp32"
  },
  "experiment": {
    "dose_sizes": [24, 96],
    "optimization_seeds": [],
    "model_order": [],
    "updates_per_model": 5000,
    "effective_batch": 16,
    "micro_batch": 4,
    "accumulation": 4,
    "evaluation_root_ids": [],
    "conditions": ["home", "target_x_p030"]
  },
  "budget": {
    "cu_available_observed": null,
    "cu_per_hour_observed": null,
    "seconds_per_update_observed": null,
    "max_cu": null,
    "max_wall_seconds": null,
    "min_free_bytes": null,
    "checkpoint_reserve_bytes": null
  }
}
~~~

null 是必须填写的缺失值，不是默认通过。此为主线示例，支线1/3使用本线真实字段，不复制主线维度/动作/条件。contract_id 对排除可变运行进度后的规范化合同求 SHA-256；运行进度另存 append-only receipts，不改变身份。

必需资产字段：role、relative_path、size_bytes、sha256、source_locator、source_revision、license/provenance。path_map 保留旧绝对路径用于审计，但执行只解析经验证的 bundle 内相对路径。拒绝逃出根目录的路径与压缩包成员。

## 3. 分阶段实现工单

### C1｜只读重新盘点与环境预检

输入：

- 工作树实际文件，以下重点路径；
- 本包各线 STATUS / AI_EXECUTION_PLAN；
- Colab runtime_preflight.json 与账户实际 CU 数据。

重点源码：

- research/p3a_data_scale/data.py、training.py、config.py、analysis.py、evaluation.py。
- research/short01_act_model_20261017.py、short01_act_data_20261017.py。
- research/p3a_campaign_v3.py、research/p3a_entry_revision_v3.py。
- src/spatial/core.py、runtime.py、backend.py。
- extensions/manipulation_lab 的 dataset.py、learning.py、runtime.py、storage.py 实际位置以仓库搜索为准。
- extensions/manipulation_lab/pyproject.toml。

输出：DEPENDENCY_CLOSURE.json、DATA_INVENTORY.json、PLATFORM_GAP_REPORT.md。列实际代码文件与 sha，不假设 root requirements.txt 或根 pyproject 存在。

验收：每个模型/数据/场景/权重依赖有来源；知道当前硬件和 Colab 状态；未测填 UNKNOWN。

### C2｜导出白名单包与 Linux 环境锁

任务：

1. 根据真实 import、配置和文件访问列出闭包。代码之外包括场景 XML、资产、骨干权重、离线 LeRobot ACT 源码及数据。
2. 对 dirty 与 Git 外文件计算内容 hash，别只依赖 commit。
3. 把 Windows 路径从执行字段改为逻辑相对路径，但原始证据不改写。建立新 portable manifest 的父合同关联。
4. 原始文件、派生文件和采样清单分层，数据重复由 hash/episode/root/family 识别。
5. 生成 Linux 可解析依赖锁。历史 torch2.10.0+cu128 / torchvision0.25.0+cu128 / lerobot0.4.4 只表明旧资产环境，不能保证当前Colab Python ABI直接兼容；若需要改变，记新平台版本和资格边界。
6. 拷贝到本地再解压、校验。对 archive 做路径越界校验，不复制 Windows venv。

输出：input archive、manifest、SHA256SUMS、Linux lock、LICENSES_AND_PROVENANCE.md。

验收：新空目录仅凭这些输入即可加载数据与模型，不访问旧 C:/... 或个人缓存。证据链追溯原始内容而不是伪造相同旧 contract。

### C3｜数据剂量接口与来源/统计验证

任务：

- 消除 24/48/两seed/四模型/96eval 的活动实验硬编码，以合同展开模型与预算；保留旧入口原行为。
- 明确 large/small 是 episode 与独立根列表，不按帧随机切 split。
- 主线保持 condition→episode→anchor 三种 RNG 的状态；方块保持 sampler/RNG 与来源索引。
- 小剂量为大剂量子集：主线24⊂96、B1 30⊂120、Can45⊂180。
- 公共归一化采用 base fit_ids 和 hash。B1 现 verify_dataset 要求与本数据拟合相符，新增 schema 合法支持共享 base stats，不能关闭验证或冒充全量拟合。
- B1 原 train_episode_manifest 的 development_only/1000updates/600秒限制不删除；新正式剂量 schema 明确预算边界。
- 保留惰性读取：主线现128帧LRU、B1 mmap。finite/hash全扫描可在输入入场时做，结果绑定不可变hash；不得每训练step遍历整个历史树。
- 保存 raw/qualified/selected/invalid/unknown/not_run 分开计数，源被排除也保留理由。

输出：两个剂量冻结 manifest，stats provenance，一次来源/张量实际读取报告。

验收：未有跨组泄漏，动作语义一致；两臂唯一主变化为已申明剂量。若选择各臂独立train-fit备选，改写估计量并在启动前冻结。

### C4｜前台 worker 与身份回执

任务：

- 使用 Python 前台进程，stdout/stderr捕获、退出码、运行标识；Linux不调用WMI/PowerShell。
- 首条 STARTED 是进程身份，不等于 scientific work；另写第一个完整数据批/optimizer update或native control的 WORK_COMMITTED。
- 正式工作与资格工作有独立计数。不能用预检模型权重作正式初始化。
- GPU准入按 torch.cuda、可用显存、设备属性与实测能力；修复Tesla T4名字不含nvidia可能误拒的问题，但不删除资源检查。
- stop指令在明确optimizer边界处理；保存累计工作、失败和退出状态。

输出：event schema、worker、一个真实工作回执。

验收：能从持久证据回答“哪一身份、在哪台机器、做了什么实际工作、执行了多少、为什么停止”，不是只有PID/启动请求成功。

### C5｜完整 checkpoint 与外部提交

已有主线恢复对象：模型、Adam/优化器、scheduler、Python/NumPy/Torch/CUDA RNG、独立sampler、步骤/计数。B1已有模型、AdamW、采样器、Python/NumPy/Torch/CUDA RNG、预算和trace，当前没启用AMP/scheduler时不需要虚构其状态。

新增：

~~~text
generation_N.local.tmp
  -> fsync/local hash
  -> copy to Drive immutable generation_N.pt
  -> reopen from Drive and verify size + SHA-256
  -> write generation_N.COMMITTED.json
  -> retain previous valid generation
~~~

Drive挂载并非数据库，不把一次 rename 成功视为云端原子提交；以不可变对象与校验回执确定可恢复性。对象与回执分开、最后提交回执；回执包含输入合同、模型ID、优化seed、更新数、父generation、大小、hash、平台身份和累计工作。

恢复规则：

- 只选验证通过的 COMMITTED generation。
- 从同一optimizer update边界继续；GPU/依赖变化不假设逐位等价。
- 同平台资格要求下一批次选择和完整训练状态可重放；跨平台模型导入另记新run，不伪装为原环境bitwise resume。
- 离线可恢复未提交计算与原生不可安全重放动作分开处理；原生UNKNOWN不自动重试。
- 保留两代+预定里程碑+最终状态；只有本次新run的可清理临时文件允许删除，且先确认外部有效副本。

验收：一次受控中断，恢复后身份/步数/采样/损失轨迹在申明的同平台标准内正确；损坏最新文件能选择上一有效代。测试具体风险，不为每个路径复制一套无意义测试。

### C6｜一次实质资格与预算测量

首次新平台做一个结合实际数据读取、真实模型更新和完整恢复的小资格单元；优先复用现有2连续vs1+恢复+1定义，计入资格而非正式效果。

在首次真实作业中测秒/update、GPU/RAM/磁盘峰值、checkpoint上传读回耗时和CU差，分离warmup与稳定段。不重复进行大量wrapper/canary工作。

若主线仍需Linux原生采集：任务必须包含真实reset/render/control/label收据；import和帮助stdout不足以准入。用现有固定失败样例与明确预算定位真实差异，失败后给具体限制结论，不进入无限启动循环。

输出：PLATFORM_QUALIFICATION.json、BUDGET_PLAN.json。任何quota预算需按实际数量计算并留中断余量；若信息不足不能自动开启长作业。

### C7｜正式模型顺序、收回与评测

- 启动前冻结3seed，若预算不足则在任何结果出现前全线改两seed并标探索性。
- 主线每模型5000、B1每模型10000；Can未冻结的更新数必须先登记。两剂量共享有效batch/精度/优化日程。
- 按配对seed平衡顺序，禁止挑最好seed或只为大剂量额外加更新。
- 固定最终update导出；中断续训保留完整capsule，推理权重不能替代capsule。
- 下载到新run目录，hash验证，读取模型与合同匹配；不覆盖旧M1或旧官方结果。
- 评测保持同平台任务资格、相同物理根/条件、相同成败谓词与模态边界。
- 支线2与支线1父轨迹同一次评测取指标，不计额外独立复制。
- 汇总所有模型、失败/未知/未运行；资源不足导致缺项的结果标INCOMPLETE。

输出：RESULT_MANIFEST.json、每模型完整日志/权重/状态、评测逐回合表、HUMAN_REPORT.md、AI_NEXT_ACTION.md。

## 4. 新平台状态机

~~~text
DRAFT
  -> INPUT_FROZEN
  -> PLATFORM_QUALIFIED
  -> BUDGET_FROZEN
  -> TRAINING
  -> TRAIN_COMMITTED
  -> EVALUATING
  -> CLOSED_COMPLETE | CLOSED_INCOMPLETE
~~~

任何阶段可以形成 FAILED / UNKNOWN；不可把工程失败转成科学零成功。重新实验须明确新的问题/资产/平台变化与新合同，不改旧终态。

## 5. 常见异常处理表

| 代码/现象 | 保留证据 | 合法动作 |
|---|---|---|
| INPUT_HASH_MISMATCH | expected/observed/path | 停该资产，重新可信导出；不接受新hash覆盖expected |
| SOURCE_PATH_UNRESOLVED | logical_id/original_locator | 补闭包/映射；不在Linux构造虚假Windows目录 |
| NO_COMPATIBLE_TORCH | Python/CUDA/解析错误 | 重建可解环境锁；差异登记 |
| GPU_NAME_FALSE_REJECT | 原始name+CUDA属性 | 新能力准入修复；保留内存/预算检查 |
| OOM | batch/precision/peak | 正式前资格冻结微批/累计；正式中停止保存，再按两臂共同新合同处理 |
| DRIVE_IO_TIMEOUT | 文件数/耗时/位置 | 打包、复制本地、有限提交；不每step读Drive |
| CHECKPOINT_UNCOMMITTED | generation/hash/step | 不恢复该代；查前一完整提交 |
| VM_RECYCLED | 最后完整回执/本次已知工作 | 重建环境并恢复可恢复状态；未知计数显式 |
| NATIVE_DISPATCH_UNKNOWN | dispatch与缺失receipt | 关闭未核验尝试，避免重复物理动作 |
| RENDER_DOMAIN_CHANGED | 同state双视图原像素与环境hash | 记录新域；不能声称旧像素等价 |
| COLLECTOR_INSUFFICIENT | 全attempt终态/条件合格数 | INCOMPLETE，不能事后缩剂量伪称完成 |
| TEST_TOUCHED_EARLY | root访问记录 | 降级探索性并规划真正新确认集 |

## 6. 交付与审查清单

可称实现完成之前，应有实际文件、实际执行记录和哈希；计划中的CLI、empty manifest与Notebook预检不算正式worker运行证明。

复核至少覆盖：

1. 两臂平台、模型、统计来源、预算和评测条件一致。
2. 24/96/3seed及各线数量已经从合同驱动，没有遗留旧循环偷偷限制。
3. 采集尝试/训练步/评测回合计数分母正确。
4. 输入/结果/完整checkpoint可恢复且没有覆盖旧资产。
5. 运行报告准确说清哪些完成、哪些FAIL/UNKNOWN/NOT_RUN、是否足够回答研究问题。

最终只提出下一项能产生新信息或正式结果的工作。不能以更多基础设施检查代替已可执行的数据和训练。

## 7. 参考

项目证据：本包 EVIDENCE_INDEX.md 与各线 STATUS.md。官方平台约束：

- https://research.google.com/colaboratory/faq.html
- https://developers.googleblog.com/colab-is-now-part-of-your-google-ai-plan/
- https://research.google.com/colaboratory/local-runtimes.html
- https://github.com/pytorch/pytorch/blob/main/docs/source/notes/randomness.md

