# Kaggle 临时资源工作流规则

本规则把现有 `doastra-colab` 的生命周期约束复用到 Kaggle 适配层。它只约束新任务，不修改 Colab 旧合同、已完成运行或历史证据。

1. **及时释放。** 每个 Kaggle 工作包必须在任务名、租期、停止新增工作的时间点和关闭余量都明确后才允许提交。保存安全边界、排空同步、导出必要证据后立即释放；释放必须有服务端确认。没有新任务时不保留会话。观察失败只能进行有界只读复查，不能因为看不到状态而重新提交。
2. **明确命名。** provider 名称由原任务内容生成可读 slug，例如 `b1-remaining-cross-process-qual001`、`act-time-formal36-kaggle-repair`。禁止使用 `run`、`test`、`server` 等无法说明用途的名称。旧 kernel 不改名，避免破坏历史身份。
3. **复用 Colab 规则。** Kaggle 继续使用 Colab 的冻结输入/源码、环境 hash 复用、Drive 或 provider 全字节哈希读回、保存余量、同步背压停止、只读观察、失败/UNKNOWN 保留、累计预算不清零和禁止自动购买规则。只有分配、工作目录和会话终止接口按 Kaggle 平台替换。

Kaggle 的取消接口需要准确的 `kernel_session_id`。kernel notebook ID 不能代替它；没有准确 session ID 时保留历史 notebook，不用删除 kernel 充当停止操作。机器可读校验位于 `research/kaggle_adapter_20261024/resource_policy.py`，它不分配、取消、上传或写运行状态。

## 2026-10-25 实测关闭路径与经验

- ACT036 已用用户电脑的 Chrome 关闭：打开原任务 URL → `View Active Events` → 对应任务的 `More options` → `Stop Session`。必须先看到任务名与版本，不能误停其他任务。
- `Cancelling…` 只是请求中；本次最终网页为 `Cancelled`、`0 Active Events`，CLI 为 `CANCEL_ACKNOWLEDGED`。两次相隔约 34 秒的额度查询中，GPU 已用时间保持 3969.621 秒、预留为 0。原 notebook 未删除，也没有重跑。
- CLI 优先：`kernels_status(ref)` 可查状态。SDK 取消路径是 `api.build_kaggle_client()` → `client.kernels.kernels_api_client.cancel_kernel_session(request)`；顶层 `KaggleApi.cancel_kernel_session` 不存在。只有取得真实 session ID 后才调用；原 `save_kernel` 回执中的 `kernelId` 不是 session ID。纯整数校验不能证明身份。
- 公共查询缺少 session ID 时立即切换已登录浏览器，不重复空日志轮询或猜 ID。本次 bearer 访问网页内部 `ListKernelVersions` 返回 403，不能把它当作已认证网页会话。
- 用户明确授权远程调试后，可读取 Chrome `DevToolsActivePort` 并连接其中的本机 WebSocket。此次端口的 `/json/version`、`/json/list` 返回 404，但 WebSocket 有效；附加页面控制须等待用户在 Chrome 允许。保持单一连接，结束后断开，不关闭用户浏览器。
- 额度必须使用 SDK `timedelta.total_seconds()`。本版本 `to_dict()` 会丢失完整天数，并产生 `3969.621.0s` 这种非法小数字符串；`account.py` 已修正展示。此前记录的 21600 秒总额不可作为真实配额，本次实测总额为 108000 秒。
- 新任务提交前必须落实可用的停止路径、原任务名称、有限租期和关闭余量；结束立即释放并取得终止证据。当前 `resource_policy.py` 是声明校验，不能据此声称所有旧提交器已经接入自动释放。Colab 旧实现和冻结运行保持原样。

## 提交回执与结果收束经验

- `save_kernel` 实际返回 `/code/lotus30/...`，还可能按标题规范化 slug。先持久记录尝试，再调用一次 SDK；收到响应先完整落盘，再解析 ID/version/ref。不能因本地解析失败而重新发车。`provider_lifecycle.save_once` 已实现这一顺序；本地响应可用 `reconcile_save` 补齐，仍需 GET 核验精确源码，不能把响应本身视作源码验收。
- 接受结果使用提交时冻结的 notebook、运行身份与时间预算；后来修改本地 renderer 不应让旧结果无法读回。服务端状态查询前后均核对同一 ID/version/source，避免把新版本状态配到旧输出上。
- 分段工作进程预算和 provider 租期不是同一个数字。003 的验收传入 worker1800秒、grace30秒、save reserve30秒；provider2400秒还包括环境、输入校验、归档与释放余量。
- 云端前驱路径 `/kaggle/input/...` 保留在证据里，本地胶囊通过独立参数读回。host 验收后生成的 `B1_PREDECESSOR_ACCEPTANCE.json` 不会自动出现在已结束 kernel 中；后继挂载必须包含该精确回执和 `state.pt`，不能只挂前驱 kernel 或猜 latest。
- STOP 禁止推进后继，不阻止收集已经完成的结果。只对内容一致的本地 journal 补齐状态；冲突内容、未知 owner 锁和部分历史产物保持拒绝，不能删锁重跑。新胶囊先复制临时文件、校验、再原子发布，避免复制中断留下可误认的最终文件。
- 本机 Kaggle 隔离环境有 SDK 而没有 NumPy；CPU 验收环境有 NumPy/Torch 而没有 SDK。用纯标准库 `provider_snapshot` 子进程桥接只读 API，避免为查询任务安装或修改全局环境。一次查询失败不是任务停止的证据。
- 私有数据集上传使用项目内临时目录；本地 SDK 的 `dataset_create_new` 会在内部对 `create_dataset` 默认重试10次。外层“只调用一次”不等于只创建一次；`dataset_transport` 已将这一步单独限制为1次并保留原始响应。已存在slug可能返回 `status=error` 对象而不抛异常，必须检查。结果不明时只读核对已有dataset，不换名字再上传。
- 索引与下载均指定 `owner/slug/1`，检查私有性和版本在读回前后未改变，核对每个文件的大小和SHA。仅显示索引成功不能证明字节正确。2026-10-25的小型传输fixture已完成私有创建、三文件索引和全字节读回；这不等于真实模型前驱挂载或训练资格通过。
- 单个输出目录的“只提交一次”不能防止换目录重复发车。`segment_operation.save_next_once` 先在同一个 canonical controller 中记录单元和 lifecycle，再进入一次性提交；失败和未知结果保留登记。此函数是内部调用边界，尚未接入通过真实资格验证的003发车入口。
- STOP 与提交登记共用控制器锁；登记前 STOP 阻止发送，登记后 STOP 阻止后继并要求已获准的调用者按真实会话身份停止当前任务。网络调用期间不占控制器锁。登记后宿主中断即使尚无 SDK 回执也只能核对，不能当作“肯定没发车”。
- 结果收集与控制器承诺分开。`b1-segment-results commit` 核对原始 SDK 回执、完整归档/胶囊/验收文件、登记的运行身份以及独立释放证据后才推进；仅 COMPLETE 不够。中断后重复相同 commit 不重复计数；STOP 后不推进。控制器本身也核对回执语义哈希和 provider，避免恢复时混用已验收记录与修改后的回执。
- 后续只读实查确认：GetKernel、GetKernelSessionStatus、ListKernelFiles、ListKernelSessionOutput 的原始响应都未给出真实会话ID；并非仅SDK反序列化遗漏。显式 `version_label='1'` 在这些旧任务查询中返回404，应读当前版本后核对ID/version，而不是猜参数。输出URL中的存储数字没有会话语义证明，不可用于取消接口。
- 参考模型传输也须与正式前驱区分。`QUALIFIED_REFERENCE_ONLY` 使用 `B1_REFERENCE.json`，不接受为 `B1_PREDECESSOR_ACCEPTANCE.json`。本次145507377字节ACT参考状态已在私有version1完整读回；只证明实际模型大小的传输，不证明GPU挂载、正式训练或资源释放。

- 当前本地 SDK 的 kernels_output 返回 `(files, next_page_token)`；默认 `page_token=None` 自动翻完后页，显式空字符串可控制第一页。新参考恢复读回使用最多8页、每页100项以及独立新目录，前后核对source/id/version/ref。`force=False`并非禁止覆盖，不能复用含历史文件的下载目录。只允许实际输出根目录的RESULTS.tar和JSON/log，过滤器回归须覆盖根归档。下载成功不等于模型验收或资源释放。
- 独立观察器对查询失败、status缺失或畸形、观察到期均保留UNKNOWN；继续查同一任务或交接核对，不能当作任务结束、重启理由或资源已释放。任务终态与单独释放证据保持分开。

- 对尚未创建的目标 notebook，本次 GetKernel 返回403；403不能解释为不存在。使用已认证账户的完整 `mine=True,user=lotus30` 清单（分页至空cursor）检查重复目标，遇重复记录/cursor或页数上限则拒绝。实际清单43项、目标缺席；不代表有权读取任何被拒绝的资源。
- SaveKernel SDK本身无自动重试，但Requests默认重定向可能再次发送POST。新参考提交边界只约束专用client：一次目标POST、禁重定向、adapter重试0、connect15/read90超时。先持久化尝试，再保存SDK响应字典，再解析身份；HTTP解析失败保留UNKNOWN。该代码仍需真实停止控制器，当前CLI只读预检，不提供发车。

## 2026-10-25 控制与凭据阻塞复核

- 官方 [Kernels CLI 文档](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#using-secrets-in-kernels) 明确说明 Secrets 创建没有 CLI 支持，需在 Notebook Editor 的 Add-ons → Secrets 配置。已认证的本机 Kaggle API token 不等于云端已关联 Drive Secret；不要把密钥写进 notebook、数据集或版本库来替代它。
- 当前 SDK 另有 `create_kernel_session`，用于创建交互式会话，返回通用 `Operation`。本次只读检查没有取得已验证的响应语义、现有会话查找或有限租期/停止链；不能因为存在该方法，就宣称旧任务可被它查询或新会话已有可靠释放能力。未调用此分配接口。
- 原 MX 的 `BoundaryAccess` 需要实际的 OFFER/CONFIRM/ACCEPTED 交换，旧 host 通过 Colab contents 提供。Kaggle 配置中填入相同路径不能提供该服务；初始 Secret 也不等于已实现续期。保留同步保存和访问边界语义，待真实通道可用后完成接入。
- 用户已授予停止和浏览器控制权限；当前缺少的是工具连接。CUA 仍仅显示空 MCP Apps，先前 Native Computer Use 审查因无法可靠确认 Chrome 当前 URL 而拒绝。不得通过另一控制路径绕过该拒绝，也无需反复要求用户重新授权同一操作。

## 2026-10-26 用户批准的 B1 纯 CLI 批处理

用户明确选择每段2400秒服务器运行时上限的纯CLI批处理，接受当前段不能立即取消，并愿意在需要时按Agent提供的准确URL与步骤手动取消。B1不再以自动浏览器即时停止为前置条件；训练范围仍为原40000updates。异常、STOP或状态未知时停止后续提交，保留当前尝试，并提供人工核查/取消提示，不虚构已取消。正常关闭改用精确源码/版本/任务终态与间隔两次的GPU预留0、已用额度不增长证据，再完成原全字节/完整状态验收。该证据不声称观察到网页0ActiveEvents，也不等同于列举所有交互式会话。新入口为scripts/run.ps1 b1-campaign-batch；原Colab、历史运行、旧浏览器释放收据不改。MX凭据续期缺口单独处理。
