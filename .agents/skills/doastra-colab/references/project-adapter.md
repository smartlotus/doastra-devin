# 当前项目适配与复用边界

路径相对 `C:/Users/28389/Desktop/doastraforgpt`。以下索引于2026-10-21按实际收据更新；它记录能力的适用范围，不是实时服务器列表。接手刷新真实owner、endpoint和结果，不可据此控制历史机器或重开旧run。

| 能力 | 现有入口/证据 | 可复用范围 |
|---|---|---|
| 权威交接 | `.ops/PROJECT.md`、`.ops/PROTOCOL.md` | 各任务原owner仍拥有自己的状态 |
| 项目科研规范 | `.agents/skills/doastra-research/SKILL.md` | 本项目强制读取；不是云消费授权 |
| 主线 CLI | `scripts/colab_cli_20261020/Colab_CLI.bat`、`cli.py`、`README.md` | 现有Ubuntu WSL官方CLI封装；以本机帮助和当前合同确认语法及范围，不能旁路其CPU/GPU限制 |
| 主线新CPU版本 | `reports/pusht_pool_a160_20261021_v1/EXECUTION_BRIEF.json`、`ADDITIONAL_CPU_CHECKS.json` | 独立新范围，CPU检查/准备证据；实际分配、112原始审计、跨VM原生兼容和新采集以原owner最新收据为准 |
| 主线环境恢复 | `reports/colab_cli_20261020/FINAL_VERIFICATION.json`、`STATUS.json` | 既有4.53GB环境归档恢复/import PASS；不等于主线GPU训练资格 |
| B1部署根D | `webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/` | 下文D均指此目录，无顶层`05_colab_deployment` |
| B1 CLI/TUI | `D/cli/README.md`、`entry.py`、`monitor.py`、具名BAT | 原特定T4已释放；历史附接入口不能当通用新机器入口，按真实命令范围核验；旧资格封口不可重跑 |
| 环境包 | `D/observations/ENVIRONMENT_ACCEPTANCE_20261020.json`、`D/COLAB_ENV_RESUME_V2.py` | 匹配平台复用已校验wheelhouse；旧freezer缺陷不可复用重建 |
| 实际GPU完整状态恢复 | `D/observations/B1_GPU_ACCEPTANCE_20261020.json` | 同一T4/固定base30，两进程、3工程更新、3代Drive挂载读回，模型/optimizer/sampler/RNG/stats/recipe一致 |
| 云存档组件 | `D/portable_unit/checkpoint_store.py` | 已有不可变对象与提交凭据；同挂载readback不是独立服务端证据 |
| 新工作包保留/容量 | `D/STORAGE_POLICY_UPDATE.md`、`D/observations/ALL_GENERATION_STORAGE_VERIFICATION.json` | 新源码保留全部完成代及容量检查，42项工程检查有通过证据；新源码实际ACT/GPU资格未测，旧冻结B1包不追改 |
| 训练适配 | `D/portable_unit/train_worker.py`、`D/cubeplace_unit/worker.py`、`D/DEPLOYMENT_STATUS.json` | 主线/B1各自配方，不互换资格；Can等按当前真实实现判断 |
| B1固定模型本机评测 | `reports/branch1_colab_final10000_eval_v1/FINAL_RESULT.json` | 原生服务资格4控制通过；正式评测1完成/9未运行，恢复被RAM门拒绝，技术UNKNOWN关闭；不代表完整成功率或可自动续跑 |
| Can环境准备 | `reports/branch3_can_r2_20261020/c1_prepare_v1/CLOSEOUT.json` | 安装/依赖检查通过但环境未持久化，CPU已释放；新repair_v2不能继承“环境已保存”结论 |
| 本地旧流程 | `scripts/run.ps1`、当前具名控制/BAT、`tools/research_wait/observe.py` | 旧run保持原冻结入口；云端流程不重开已关闭尝试 |

`D`是文档缩写，执行前展开成真实路径。当前工具所有权由 `.ops/PROJECT.md` 和远端owner记录确认；不在 skill 固定活跃会话ID/URL/endpoint。

## 已核对的边界

B1原始T4资格未包含释放后新VM的完整训练恢复、六模型训练或闭环评测。随后本机1/10案例评测是另一个范围，不能追写进旧云资格。不能把任何一个PASS扩展成主线/Can/SmolVLA均可训练或无人值守云循环已验收。环境归档SHA与恢复凭据从上述原始文件读取，不在多个配置硬编码复制。

新源码已去除worker自动裁剪已提交代的调用并通过保留/容量工程检查；类中仍有历史prune能力，不代表新工作包允许调用它。确认实际归档与收据中的源码指纹匹配后复用；旧B1冻结包的历史保留政策、COMMITTED持久性层级保持原样。

仍需逐工作包核验的执行能力：独立provider读回/完整训练fresh-VM恢复、网络挂载I/O有界中断、脱离本地控制的远端到期释放。主线丢VM后找回元数据，不能充当这些资格。CPU环境和审计工作不必为缺少GPU资格分配GPU；只验收自己会使用的路径。

## 新训练接入的最小工作

按任务类型冻结有限合同 → 本地准备/已有包核验 → 具名VM与Drive写回准入 → 对应实际后端资格和阶段存档 → 验证所需的恢复/生命周期/背压/有界释放 → 原owner正式入口。按范围复用有效资格；无需为了文档升级、CPU包准备或只读审计重做完整GPU矩阵。要求跨VM完整恢复的工作包须有对应证据，不能静默降低要求。

不因服务器更快改变动作语义、统计、种子、评测终点或确认数据用途。SmolVLA当前手动启动限制仍有效；需由用户针对该范围改变后再迁移/执行。

## 换项目/换AI

将整个 skill 目录及所需项目自有规范随项目带走，读取目标项目入口并替换本映射。不得继承本项目的Google账户、Drive目录、服务器、旧授权、模型配方和科学门。没有自动skill发现的AI直接读 `SKILL.md`；是否出现`$doastra-colab`由宿主发现机制决定，文件存在不等于已全局安装。
