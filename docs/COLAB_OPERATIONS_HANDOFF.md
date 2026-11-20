# Colab 近 24 小时操作经验与接手手册

版本：2026-10-21。观察范围：北京时间 **2026-10-20 21:20 至 2026-10-21 21:20**，即 UTC 10-20 13:20 至 10-21 13:20。必要更早前因另标注。本文件依据本地原件整理，不是实时资源清单、发车许可或新的实验账本；本次只做文档核验，没有连接云端、安装环境、运行开发测试或训练、分配/停止机器、修改凭据，也没有提交或推送。

**先读最新 [CURRENT_DISPATCH](../plans/project_realignment_20261021/CURRENT_DISPATCH.md) 增量，再用本手册。** [.ops/PROJECT.md](../.ops/PROJECT.md) 是唯一当前交接摘要；原 owner 的合同、运行账本和 provider 回执决定事实。R0 决策、公共端管理 CLI/凭据/资源、各研究 owner 独占本线执行、E1 核证据。八个 owner 的实时监管另有任务负责，本手册不接管。网页科研仍暂停，既有权限拒绝不换工具或路径绕过。

## 1. 新 AI 的十分钟接手顺序

| 时间 | 阅读与核对 | 应得结论 |
|---|---|---|
| 0–2 分钟 | 根 AGENTS、doastra-research 正文及本任务参考；PROJECT 和 CURRENT_DISPATCH 最新增量 | 本次是只读、准备、资格还是正式运行；唯一 owner；用户是否改变暂停/消费边界 |
| 2–4 分钟 | [合并执行方案](../plans/project_review_merged_20261021/README.md) 与本线最新合同/修订；不要从旧 README 的“当前”直接发车 | 精确源码、输入、允许工作量、旧费用、租期和次数；新修订是否仅准备 |
| 4–6 分钟 | 原 ALLOCATION/INTENT/claim/SDK 回执索引、OWNER/EXIT、FINAL、释放回执；有权限的公共端才查实时库存 | alias、endpoint、UUID、boot、PID/创建时间是否对应；UNKNOWN 是否尚未解决 |
| 6–8 分钟 | 本线环境/数据/processor/原生资格，provider 全字节读回与已确认 generation | 哪项已通过可复用，哪项只本地测试；缺失不能被总报告的 PASS 覆盖 |
| 8–10 分钟 | 本文故障表，原错误附近日志、相关函数及修复票 | 选择已验证路线；明确下一项由谁执行及停止条件，避免重做已过批次或重复租机 |

最低证据包是“合同与源码 hash → 请求与实际回执 → worker/child 身份及退出 → 单元原件/COMMITTED → provider 读回 → 释放确认”。只有聊天 active、CPU 存在、心跳 RUNNING 或本地测试 PASS 都不够。若只是阅读本手册，不需要执行账户查询或任何启动命令。

证据标签：**云端实测**表示指定版本真实远端路径；**本地测试**包括 Windows/WSL 实际子进程或显式 fixture；**源码核对**只证明实现；**建议/待验证**不能作为资格；**UNKNOWN**表示缺决定性证据，不能自动变为 0、失败退款或重放。下文的 `[E编号]` 在末尾映射相对路径、字段/函数和证据时间。

## 2. 可复用环境与命令：固定身份，不固定机器

### 2.1 Windows、WSL 和 Colab 的边界

- Windows 是当前协调、PowerShell/BAT、私有文件 ACL 和部分 controller/guard 的宿主。WSL 使用 Ubuntu-24.04；官方 CLI 位于项目 `.runtime/colab_cli_20261020/venv`，锁定 `google-colab-cli==0.7.4`。这是现有部署身份，不是要求重装全局工具。[E01]
- 本机 CLI Python 是 3.12.3，云环境是 3.13.16（历史 B1 T4 资格为 3.13.15）；不要混用 cp312/cp313 wheel。最初 filelock 4.2.4 在 Windows 挂载目录的 ReadWriteLock hardlink 校验失败，固定 3.29.2 后本机 settings-store/version/pip check 通过；这是该本机路径的兼容处理，不能泛化为云失败根因。[E26,E24]
- `exec -f`、upload/download 的文件路径按 WSL/Linux 解释；Windows 绝对路径应由 `wslpath` 转换成 `/mnt/c/...`。Colab `/content/...` 是另一台机器的临时盘，不能拿本地路径代替。Drive 对象 ID/完整 hash 与挂载路径也不是同一接口。[E01,E03]
- Colab 控制 OAuth、DriveFS 挂载授权、持久 Drive API OAuth 是三件事。CLI 已登录不证明 Drive 可写；Drive API 通过也不证明某个新 VM 的环境恢复或完整训练恢复通过。[E03,E04]
- refresh credential 和 client secret 只留本机既有私有目录；VM 只收 access-only 文件。软件 namespace 是客户端约束，不是 Google 强制的文件夹级权限。不要把 token、代理完整 URL、授权码、SDK 私有返回内容复制到文档或源码包。[E03,E11]

### 2.2 已实测环境矩阵

| 路线 | 可复用身份与证据 | 不可推导 |
|---|---|---|
| 主线 CPU / ACT import | 10-20 21:33 的真实恢复：Linux x86_64、CPython 3.13.16；torch 2.10.0+cu128、torchvision 0.25.0+cu128、LeRobot 0.4.4、numpy 2.2.6、pillow 11.3.0、safetensors 0.6.2；4,531,578,880 B 归档 SHA `2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f`。[E02] | cuda_available=false；0 formal updates，不能当 GPU 资格 |
| Smol S1/R2/G1 | 相同基包加本线固定 supplement；transformers 4.57.6。S1 环境 provider 持久化、R2 两真实 batch、G1 完整 processor 分阶段通过。[E16–E18] | safetensors 0.6.2 对此 Base 严格加载失败；“ACT import 通过”不能替 Smol 加载 |
| Can | 独立 365,117,440 B、31 固定版本环境；SHA `db1accf72b29bcec5a89008f8d3edd48170f17a1b479070d34664e05400b9db2`；C2/C3/C4 实际恢复。OSMesa LOCAL 路线的资格逐级推进。[E19–E21] | 不是主线/B1 通用原生包；MAKE/CLOSE、RGB、动作、独立 reset 各自验收 |
| pip bootstrap | 独立 `pip-25.2-py3-none-any.whl`，1,752,557 B，SHA `6d67a2b4e7f14d8b31b8b52648866fa717f45a1eb70e83002f4331d07e953717`；WSL Python 3.12.3 离线实测 47.1567 s。[E15] | 该票本身不是 Colab 3.13 或模型资格；后来 S1/R2 实测另看本线回执 |

首选 **原 manifest + 完整对象 SHA/长度 + ABI 匹配 + 固定 lock 的离线恢复**。安装成功后尽早持久化环境，不等后续科学资格；早期 Can 已发生 pip check PASS 却到期没有保存环境，之后不能宣称环境可复用。[E23]

### 2.3 可核对的命令入口

以下语法已核对项目源码/README；本次未执行。前两条是只读账户查询，只由已有观察职责的 owner 在需要新样本时调用，不必每个接手 AI 重复查询：

```powershell
# 项目根；历史固定 alias 不在此复制为启动配置。
scripts/colab_cli_20261020/Colab_CLI.bat sessions
scripts/colab_cli_20261020/Colab_CLI.bat usage

# 凭据维护兼访问核验，会强制 refresh 并写本地凭据缓存。
# 仅现有公共凭据 owner 在既有授权流程内串行调用；不是接手时的纯只读命令。
& './webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/Drive_Transport.ps1' status --refresh
```

源码 `drive_transport.py:107–120` 的 `LocalAuth.bearer` 在 `force` 或凭据无效时 refresh 并保存 token；`status` 分支在第 379–386 行调用它。因此不带 `--refresh` 的普通 `status` 也可能自动刷新和写缓存，不能标成纯只读替代。只需查看既有证据时读取 T0/owner 的脱敏回执；本次没有执行上述凭据命令。

安装入口是 `scripts/colab_cli_20261020/Install_Colab_CLI.ps1`；它先检查既有 venv，存在即拒绝自动重装，再通过 WSL 用 `requirements-cli.lock` 安装和 pip check。仅在新环境任务明确授权且原环境确实缺失时使用，不为排错反复执行。[E01]

离线恢复的实际命令形状来自 `COLAB_ENV_RESUME_V2.py`：

```bash
# py、frozen 必须来自已验证的本线恢复目录；这是命令形状，不可原样替代冻结 launcher。
"$py" -m pip install --no-index --require-hashes --find-links "$frozen/wheels" -r "$frozen/linux_requirements.lock"
"$py" -m pip check
```

Colab 的新 venv 不应盲用默认 ensurepip。Smol attempt002 的迁移入口这样做而失败；改 `venv --without-pip` 后，又因旧大包没有独立 pip wheel 失败。复用现成 bootstrap 和固定补充 wheel，不临场联网解依赖。[E15] `COLAB_ENV_RESUME_V2.py::freeze_wheels` 只识别 wheel 顶层 `.dist-info/METADATA`，排除 setuptools vendor 内嵌元数据；不要把多层目录都当发行版后删包重装。[E02]

已有 no-pip venv 的依赖检查可复用本线已修的 host pip `--python` 调用，而不是因目标解释器没有 pip 就重装环境；10-20 主线已实际采用，未重装或重放 native。[E27] `COLAB_ENV_RESUME_V2.py` 自带历史 PAYLOAD/WORK 常量，是原包恢复证据，不是可直接对任意新 VM 执行的通用安装器。

新训练/采集的启动命令不能跨线通用化：读取当轮 `Launch_*.ps1`、合同和已消费状态，由原 owner 执行。历史 `new -s ...` 示例、旧 endpoint、旧 token、旧截止时间都不是今天可重放的命令。范围拒绝不可用原生 CLI 旁路。

## 3. Drive 与存档：四层成功必须分开

`VM_SAVED → DRIVE_MOUNT_READBACK → PROVIDER_READBACK → FRESH_VM_RESTORE_VERIFIED` 是不同强度。挂载同目录读回可能受缓存影响；`resolve` 仅绑定唯一 file ID/大小及可用 provider checksum，不是内容验证。`get`/`put` 的完整字节 SHA 回执才支持相应 provider 层；完整训练恢复还要反序列化、状态比较和下一步复算。[E03,E04]

10-21 15:08 的 T0 实际完成首次登录、另一进程 refresh、97 B 新对象和 34,088,960 B 旧原生环境全字节读回，0 VM。不要继续引用早期“尚未 provider-qualified”的标题否认它；也不要扩成全项目无人值守资格。[E03,E04]

Testing 模式声明不是永久授权保证，原件明确 refresh 生命周期有限。此处只记录项目当时接口行为，不据此修改 Google Cloud 模式、scope 或凭据。账号同意过期/撤销须由原公共 owner 正常处理，不能延长本地 expiry 字段。[E03]

大科学包和环境包预存 Drive，VM 用确切对象 ID/hash 取回，CLI 只传小 bootstrap。10-20 21:45 的 B1 345,047,040 B 原 tar 传输在已确认 83,886,080 B 时 ReadTimeout；当时改无损压缩传输 135,215,198 B/2 MiB 块是后继方案，原回执本身不证明后继成功。[E05] 不把压缩传输 hash 与解压后的冻结 tar hash 混用。

每代关闭文件 → 长度/SHA → 上传 → provider 完整读回 → 最后提交 marker；旧完整代保留。新工作包要求所有已完成代保留，检查实际 source 是否仍调用 prune，不能热改旧冻结包。只下载本地小型证据；大权重/环境/优化器留云端。空日志须记 0 B 和空 SHA；缺失日志是 UNKNOWN，不能补造空文件。[E17,E24]

## 4. T1 凭据续期、safe boundary 与 ACK

T0 只解决持久授权，不自动解决长任务续期。access-only 的真实 expiry 必须覆盖下一单元、同步和安全余量；不能把约一小时 token 当作 100 分钟资格。短任务可在实际 lifetime 足够时覆盖整租期；长任务在原 controller 内续期，不增设第二凭据 owner 或 observer。[E03,E06]

已经实现并有 15 项本地真实 child 测试的 kernel-free 序列：[E07,E08]

1. worker 在 `opened_root is None`、无 pending 对象、无 scientific write in-flight 的安全边界发具名 REQUEST，绑定 endpoint、旧 slot SHA、请求 SHA、有效期需求和单一 deadline。
2. 原 controller 调公共 auth owner 强制 refresh；只上传不可变 access candidate，再下载核 SHA，生成 `CANDIDATE_READBACK_ONLY` offer。此时尚未激活，不能记 T1 PASS。
3. 原 worker 再查身份、expiry 和安全边界，保留旧 bytes，在同文件系统临时文件写完/flush/fsync 后 `os.replace` 原子切换；用既有同一个 Objects/ShortAuth 执行真实 provider probe。
4. 只有 provider 完整成功才发 `ACTIVE_AND_PROVIDER_VERIFIED` active receipt；本地 fixture 使用不同状态，不能混充。
5. controller 下载 active receipt，另读 active private slot 核 SHA，再发绑定 receipt SHA 的 CONFIRM；worker 收到确认才能放开新科学 root。

每事件有稳定 request/claim/offer/probe/active/confirm/terminal 身份；重复已成功事件只复用证明，不重 probe/收费；失败或 unresolved claim 拒绝重放。普通可处理失败回滚准确旧 slot；进程突然消失时不承诺已回滚或永远 exactly-once。源码用了文件 fsync，但不能据此承诺整机断电后的目录事务持久性。[E07,E08,E11]

**实际云验收尚未完整通过。** B1 21:07 左右的独立资格：initial 全链 PASS，forced renewal 的发布、worker 激活和 provider probe 成功；controller 确认阶段 `CONTENTS_ACTIVE_PRIVATE_SLOT_GET_DURING_CONFIRM` ReadTimeout，`renewal_confirmation_file_exists=false`，整体 `CLOSED_FULL_T1_NOT_PASSED_RENEWAL_CONFIRM_READ_TIMEOUT_RELEASED`。87.9856 s 后释放，释放后两个 probe 对象独立读回成功。remote child exit 未取回、rollback 未观察、网络/服务唯一根因 UNKNOWN。[E09] 因而“worker/provider 已过”与“整个续期闭环已过”必须分开；不能用 15 个本地 PASS 或这次部分成功启动续采。

早期 CONT100 的 nested kernel exec 激活超时，ACK false，queue exit 2 并保留 35/98；controller 消失却无启动日志/退出回执，因果 UNKNOWN。不得再让忙内核前台执行第二个激活脚本来假设解决；新方案把切换放在原 worker 安全边界。公共共享接口的采用仍由其原 owner 负责。[E06]

## 5. 打包/解包必须验完整 prestart

| 实际问题 | 已验证处理及验收 | 不可做 |
|---|---|---|
| B1 V2 START_STATE 被 pretty/compact 重新序列化，语义相同但 byte SHA 不同 | 原状态 copy bytes；保留原 hash。再穿真实 prepare→tar→fresh 解包→独立 child | 重算旧 hash 冒充输入未变；只测内存 JSON 相等 |
| B1 V3 第三租期缺 HISTORICAL_ALLOCATIONS，exit 1 | V4 从 `remote_source_sha256 ∪ static_input_sha256` 建包，再加 CONTRACT/准确 START_STATE；21 成员/245760 B，真实完整 prestart 正例 exit 0、删历史文件反例 exit 1；12 remote+7 static 都验证，0 native/root [E10] | 只复制 Python 文件；跳过历史租期文件；将 V4 本地 PASS 说成云端采集通过 |
| 本项目只枚举文件等打包规则可能遗漏空输出目录，导致首写账本路径不存在；tar 格式本身能保存目录项 | receiver/启动层在首写前显式创建本合同输出目录，并在实际解包后验证。E25 仅支持本项目的具体打包经验，不是 tar 的通用限制 [E25] | 用删除锁/重建整 run 解决；假定开发机已有目录会随包出现 |
| 早期异常发生在 logger 建立前 | 从最早 child 启动起重定向到持久文件，关闭并 hash stdout/stderr，留真实 exit 和身份 | `capture_output` 后只抛 RuntimeError 丢弃原错；“日志没读到”写成“日志为空” |

B1 V3 原件已保留 821 B early stdout、精确 PID/start_ticks/boot 与 exit 1；静态缺文件发生在 provider/native/科学入口前，由控制流和原 trace 支持这一范围，而不是泛称所有无 FINAL 情况都为 0。[E10]

历史分配文件是成本与跨 lease 接续输入，不是可省略的报告。旧 3 次 2024.038264 s 和后续失败费用跨版本累计；新包通过不重开旧 `allow_next_lease=false`。[E06,E10]

## 6. 分配事务：先持久 UUID，再 SDK 原始返回，再 alias

M2-R3 在 20:01 有 ALLOCATION_REQUEST 和 `CLI_NEW_CLAIM.requests=1`，但原执行 handle 丢失，本地 session store 空、alias NOT_FOUND、ALLOCATION 回执不存在。SDK 原路径只在 assign 返回后写 SessionState/history，临时 UUID 没存下来。因此是 **分配结果/所有权 UNKNOWN**，不是已证 0 VM。[E12]

新代码模式应核对实际采用版本：[E11,E13]

- 用排他创建保存 UUID、scope/合同、ticket hash、owner、原 lease 起点和 hard deadline，flush/fsync 后才付费 assign。重复 claim 在请求前拒绝。
- SDK 返回先保存到私有位置；返回可能含代理凭据，不打印、不进 Git。随后保存脱敏 endpoint 回执，最后才写 alias/store。即使 alias 写失败也保留真实返回。
- 超时/中断保存 phase 和 UNKNOWN，不再 POST；已有 UUID 可只读 GET 同 UUID 或读取已捕获原返回。GET 没返回 endpoint 也不是自动新租许可。
- 分配返回为预先存在的 foreign endpoint 时拒绝控制；库存里“唯一剩下一台”不构成所有权证据。不能为补账手造 ALLOCATION 或绑定猜测 endpoint。

主线 `allocation_intent.py` 的 4 项本地测试通过，但未集成冻结 R3，无法恢复丢失 UUID。B1 新资格另有实际 `durable_assignment.py`，不可混写成主线已修。文件排他/原子发布不等于 Google 端 exactly-once 保证。[E11–E13]

未知 CPU 身份保持 UNKNOWN，由公共端/R0 等待针对该实例的用户处置决定；本手册不停止、不认领、不清 claim、不补租。此快照不证明后来库存状态；下一位必须查最新派工和原回执。

## 7. 费用、freshness、配额与时间

**算术使用官方 raw numeric，展示值仅展示。** 真实字段为 `get_consumption_user_info.paid_compute_units_balance`，同时保存 `account_total_rate_cu_hour`、`sample_epoch`、查询开始/结束时间、returncode 和安全错误输出。Can C2 曾拿显示 194.91 与精确基线 194.90614979833947 比较，误判 credit；27.741 s 的失败租期照计。V2 统一同一 budget_decision，7 项精度回归及实际 VM ADMIT 支持修订，不靠放宽 epsilon 解决。[E19]

M2 原 runtime 的 `budget-json` 非零导致关闭，后续同只读命令 9.139 s 成功并不能倒推出原错原因；保留 UNKNOWN。新 v2 有真实只读 observer 和本地预算边界票，不等于 v3 已启动。freshness 应以**查询返回后的时间**检查；M2 时钟诊断中返回后 sample_age=0.1485 s，不能拿请求前时间把新样本判未来。[E14]

缺字段、NaN、过期样本、网络失败或未确认 credit 时不启动新工作。共享账户降额包括其他线消费和结算延迟，可作明确保守门；不是本机精确费用。最后租期内 sample 也不是最终结算。credit 单列，不能冲销历史失败耗用。rate 是全账户，并发增加会使“下一 root + 收尾”的预留不足，即使本线暂未花完。[E09,E14,E19]

10-21 调度中的 20 CU/no purchase、各线份额、19 CU 停新增、日内截止和更短合同上限仅是**该日历史授权记录与调度声明**，不是本手册授予的权限。M2 未执行修订的阶段共享门从 1 改为 2 CU，是 R0 提出的调度修订，派工将其描述为原 mainline 5/global 20 内取舍；当前监控未核到该项逐项用户确认，授权边界仍待澄清。本手册不将此解释为“无需确认即可执行”，也不授予预算增加或延期权限。原 owner/公共端须先以实际授权记录解决该边界，保持已执行旧合同、费用和截止不变；不得将这些数、余额、费率或截止搬到明天。[E00]

下一单元准入至少需要：`now + 单元最坏时间 + 保存/同步/释放余量 <= 原 hard deadline`，并满足累计 CU/墙钟/次数等更严界限。每个阶段都检查；expiry、request window、lease deadline、CLI 请求 timeout 是不同钟。Can 旧 client 在 configure 固定 now+60 s 后，后续只读观察过窗失败；新逐请求预算 helper 当时仅离线验证。[E21]

独立 VM 无人为数量帽，但真实 provider 配额、总消费、同 run 单 writer、同 endpoint GPU/渲染冲突仍保留。没有任务不租空机。释放要记录请求、返回与服务端 absence；返回 stop 成功、关浏览器或 CLI timeout 都不能单独证明停止计费。Can 早期实际 stop 返回已超过原 lease 26.261 s，原件如实保留，不写成硬上限完美执行。[E23]

## 8. Controller、网络和观察故障

本地 AI capacity 中断、controller 消失、WSL DNS、Contents ReadTimeout、WebSocket 中断、worker 异常和 provider VM 消失是不同层。

- 10-20 首次 setup 因 Drive 未挂载在远端报 traceback，但 upstream CLI 返回 exit 0；项目包装器后来加入新远端 Python error 检查。验收须合看退出码、远端异常、业务 FINAL/COMMITTED，不能只看 shell 成功。[E26]
- 10-20 23:46 附近大 base64 传输 IncompleteRead/WSL DNS 失败时，既有任务 owner 的 Windows 8 MiB ranged authenticated Jupyter 只读 fallback 两份下载分别 8.578/48.156 s 且 hash 匹配；没有内核执行或全局网络改动。它只适用于已授权的确切 endpoint/文件和既有认证，不是绕过认证/宿主拒绝的替代通道。[E27]
- 10-20 23:54:02 的原始生命周期记录用同一 PID/startticks/boot 加新增提交，支持该原生 collector 在本地 CLI/observer 退出后继续；不覆盖 GPU 生命周期、跨 VM 恢复或电脑关机后的释放。本地 alias 缺失也不等于 provider 无 VM。[E27]
- S1 的模型服务中断时，云 worker 仍继续记录 batch 失败和终态，guard 正常回传/释放；不能归因“聊天中断杀了训练”。[E16]
- G1 DNS/T1 背压/锁忙在构模前发生，后来同实例恢复。没有证据支持改系统 DNS/VPN、重授权或重租解决。票已 CONSUMED 后传输被 new 准入门拒绝，后以显式 runtime revision/运行期凭证修正同实例传输，旧票不改回 ADMITTED，成本/截止不清零。[E18]
- CONT100 WMI 启动没有留 stdout/stderr/handle，后来 controller 不在；Windows Application 查询无匹配事件也不能证明没崩溃或指出 OOM。新 retained guard 本地验证记录 child PID+创建时间、闭合日志、EXIT 后再 closeout；guard 自己死亡/Windows 关机/云自释放仍未验。[E06]
- Windows fixture 请求 1 s `subprocess.run(capture_output=True)` timeout，因后代保留管道到 4.203 s 才返回；文件重定向和精确 child/descendant 身份处理通过本地试验。这不是历史失踪因果证明，也不自动覆盖 WSL 内核进程。[E06]
- CLI `drive.mount` HTTP400 与后续 `/api/kernels` 404 未确定唯一原因；相同账号、同意完成也可能失败。旧 600 s auth wait 配置未独立硬执行，不能称已验收；T0 持久 API 后应复用已合格授权，不再机械要求用户反复登录。[E15]
- 早期 B1 首轮是真人同意后 FINAL_POST 400；第二轮只有 GET200/DRYRUN_POST200，新的同意未完成、FINAL_POST 根本未调用，随后取消。HTTP200 不能单独证明 Drive 准入；第二轮不是又一次 POST400。旧报告的 SERVICE_DISABLED/待持久传输结论是当时状态，后来 T0 已覆盖，不可用旧结论触发重复配置。[E28,E03]

处理顺序：先原件/最后确认时间 → 同 endpoint 的已验证只读备用路径 → 在原有限次数/timeout 内重查 → 记无法观察区间。活动内核不插入前台诊断，不重新 exec 科学 child、不清锁、不自动替代 VM。worker 独立、持久化独立、到期释放独立分别验收；当前 Windows/WSL/网络仍可能是续期与释放依赖。

## 9. 模型、原生和数据接口经验

### SmolVLA：batch、注册、processor、strict load 逐层看

S1 接受逻辑只允许 state `[1,5]`，而原生接口支持 `[B,T,5]` 的末帧；原组合断言未先保存 shape/finite/mask dtype，确切失败项 UNKNOWN。R2 两真实 index 8401/19397 各 24 项 PASS，真实 state `[1,1,5]`、action `[1,16,2]`、bool mask `[1,16]`、双相机 CHW，全有限；不要为过门 squeeze 原数据或平移标签。两窗 16 有效/0 padding，不能说已验证非零 padding loss。[E16,E17]

配置保存有 `type: smolvla`，`type(cfg).from_pretrained` 错走具体子类，draccus 拒绝 type。正确入口 `PreTrainedConfig.from_pretrained` 走注册分派，feature 比较按 enum 值和 tuple(shape) 语义。R2 仅 config/pre/post JSON，不含两份 Normalizer/Unnormalizer safetensors，故不完整；G1 已真实五文件 provider 保存/重载/全状态相等并释放后读回，才是完整 processor PASS。[E17,E18]

G1 strict Base 加载拒绝 199 键（vision197、connector1、lm_head1），源都是 BF16。云 safetensors 0.6.2 在复制前拒绝 dtype 不等，本地历史 0.8.0 走 PyTorch 允许目标 dtype copy；199 集合与历史 BF16→FP32 cast 集合一致。**G1 目标 tensor census 没导出，逐键目标 dtype/shape 仍 UNKNOWN**。轻量元数据反例支持 loader 差异，不是完整模型验证。[E18]

后继方案先保存真实 target census/load plan，检查全 500 key/shape/批准 cast/tied alias，仍 `strict=True`，加载后逐值等于源按目标 dtype 转换；只允许历史合格 cast。不得 strict=False、跳过视觉键、换 Base、升级依赖后称原环境已过。截至本窗口完整候选尚未云验证；G1 `forward_started=0/optimizer_reserved=0/optimizer_returned=0`，没有 step-zero/step2/主3/恢复3 checkpoint，不是训练负结果。[E18]

### Can：OSMesa 可见性、RGB 与 reset 不是同一个门

C2 同 VM 四格：GLOBAL 预加载有/无 × RLIMIT_AS 8 GiB/不设。无 GLOBAL 两格 PASS，有 GLOBAL 两格 SIGSEGV，栈在 llvmlite pass manager/FFI；支持加载可见性影响该冷 JIT，排除“必须有 8 GiB AS 才崩”的解释，不证明某个 LLVM 符号冲突。[E19]

C3 保留原库/JIT/缓存/输入，OSMesa 在 OpenGL.platform 导入前走 LOCAL，数学及真实 MAKE/CLOSE/GC PASS；未渲染/控制，native 内部计数 UNOBSERVED_NOT_ZERO。C4 重新通过六状态双相机 24 RGB/分割；第一项 x_negative 做 1 control/25 physics，累计 34 render，第二项之前 reset 整体签名漂移，剩余 13 未跑。[E20,E21]

整体 hash 只证明不同，不说明字段。离线精确源码含 reset 末尾 force_update 前史后出现 `_sampled` 候选模式，是纯类重现，不是实际 C4 组件确认。RESET-COMPONENT-R1 在初始 access 原子激活/读回失败，父进程丢弃 nested stdout/stderr，0 native，67.214 s 已释放；不可直接归为 Drive 拒绝、MuJoCo 或 B1 同一种超时。[E22] 新 publisher 日志修订的本地 PASS 不证明 activation 已修。

### PushT / ACT：恢复时序和来源比“能导入”更重要

原主线 112 份原始审核中 99 合格（home52/shift47）、8 LABEL_FAIL、5 RESOURCE_CENSORED；旧 UNKNOWN 和无持久记录曝光未知仍保留。24/96 数据门未成立，不能补一个伪轨迹过门。单条排除训练的 49 步时序样本只支持读取/恢复不对称，不是 49 个独立 episode 或 RGB 跨 VM 复现。[E00,E13]

新 exporter/adapter 必须保持真实 SOURCE_RECEIPT、每来源 whitelist/content hash/root/condition 与环境/观测/动作语义资格；不把旧 Windows 与新 Linux 同名任务自动混池。A01 合成 95 旧+1 新测试与 A02 两 seed 推导 4 模型/20000 updates/320000 windows/384 episodes 通过，只是本地接口证据；真实数组导出、pool admission、ACT GPU 更新与完整恢复仍未跑。三 seed 六模型旧合同不改。[E13]

ACT chunk 执行时序、观测时点、N 动作/N+1 状态、source ID、stats/split 和 optimizer/sampler/RNG 必须随冻结配方；不能用 import/forward loss 证明学生学会，也不能为“修时序”未经依据移动标签。历史 B1 同 T4 两进程 3 工程更新/恢复资格不是释放后新 VM 训练恢复，更不是新六模型训练。[E24,E25]

## 10. 故障速查：证据优先于重试

| 症状 | 证据/原因边界 | 已验证处理与验收 | 不可做 |
|---|---|---|---|
| ensurepip / offline pip 失败 | E15；默认 venv、另缺 pip wheel 两个缺陷 | 无 ensurepip bootstrap + 精确 wheel；本地 Linux 实测，后续云环境另验 | 重租 L4 当安装修复；全局 pip 升级 |
| wheel freeze 重复元数据 | E02 `freeze_wheels` 顶层过滤 | 保留原 wheels，按顶层 METADATA 建 hash lock | 下载全套、删除 vendor 内容 |
| Can dependency_download / license metadata | E23 原日志 `project.license`/metadata-generation-failed；另有 duplicate distribution | 后来固定 31 版本环境实际恢复见 E19/E20；优先已存归档 | 从一个错误猜所有依赖版本，宣称旧环境已保存 |
| 大 tar upload ReadTimeout | E05 只确认部分 bytes | 小 bootstrap + Drive 对象完整 SHA；续传按同 session | 无界重传、用 partial 当完整包 |
| state hash mismatch / 历史文件缺失 | E10 原 stdout 和真实 prestart | 原字节复制；完整依赖并集包；真实正负例 | 改旧 hash、删历史分配账 |
| budget credit/过期样本/只读非零 | E14/E19；精度误差已证，原 M2 命令故障因果未知 | raw numeric + freshness + 原输出；有界只读失败闭合 | 用两位余额、旧值续跑、加容差/预算掩盖 |
| claim 有但 ALLOCATION 无 | E12；SDK 返回和 UUID 未落盘 | 保持 UNKNOWN；新 helper 先 intent/返回再 alias | 认领库存唯一机、再 new、清 claim |
| 续期 ACK false | E06/E09；旧 nested timeout 与新确认 GET timeout 分开 | worker safe boundary；候选/active/CONFIRM 分层；最新整体未过 | 只看 probe PASS 放新 root |
| controller 不见/心跳旧 | E06；无退出因果 | 具名 PID+创建时间、从启动起日志、实际 EXIT；本地 guard 验证 | 猜 OOM/聊天导致，kill 不明 Python |
| config `type` invalid | E17 | 基类注册 loader；G1 实际 processor PASS | 重测已过 batch、删判别字段伪装成功 |
| strict 199 keys invalid | E18；源 dtype/cast 对应已证，G1 target 未取 | target census + 批准 cast + strict/500 逐值方案待完整验 | strict=False 或随意升级 |
| Can SIGSEGV/reset 漂移 | E19–E22 | LOCAL 有限资格；组件诊断待真证据 | 关 JIT、放宽签名、补跑剩 13 掩盖失败 |
| access 激活 RuntimeError 无正文 | E22；child 原输出丢失，根因未知 | 新日志修订保存 parent/nested/exit；当时仅本地通过 | 将缺日志归成权限拒绝、复发远端请求补历史 |

## 11. 窗口末状态与下一接手任务

这是截至 21:20 的历史停点，**不是新的调度**；若 CURRENT_DISPATCH 更新，先读增量再行动。

| 路线 | 已有事实 | 下一项与 owner |
|---|---|---|
| 公共端 / M2 | R3 请求结果 UNKNOWN；无可绑定的原 UUID/SDK 回执；旧采集数据与成本封存 | 公共端/R0 对未知 CPU 做授权处置和账目核对；主线不重发旧票。独立 ACT 准备可由原 owner 继续 |
| B1 | 新 Linux 35 合格、98 未运行，目标 120 缺85；V4 包本地过，CONT100 续期失败；新独立 T1 初始成功/续期确认失败且释放 | 原 B1/公共端处理准确 readback 层有限新版本，先取得完整 T1，不能自动续采；新六模型仍 0/6 |
| Smol | R2 两 batch 和 G1 完整 processor 可复用；G1 strict Base 失败，L4 已释放 | 原 Smol owner 按新合同做 census/strict cast 与完整恢复工程资格；资源准入仍用新票，不提前运行正式 250/1000 |
| Can | C4 图像过，1/14 动作与 reset FAIL；组件包 activation 失败、0 native、已释放 | 原 Can owner 新 publication 可观测性版本；真实激活通过后才按最新有限范围做组件证据；不自动训练 |
| B2 / E1 | B2 专家阶段诊断、论文内部整理是独立产物，不是学生学习结果 | 读取实际新来源/学生输出后再接续；不为保持聊天活跃租机或重复处理旧父轨迹 |

窗口后的新提案、票或回执不纳入本版历史结论；特别是 B1 readback R2、Can publication R2、Smol strict-load R1 可能继续前进，必须由实时监管/原 owner 更新权威入口，不由本手册宣布执行结果。

## 12. 证据目录、过时结论与审查边界

路径均相对项目根；Markdown 链接从本文件展开。字段/函数是稳定定位键；原件时间优先于文件修改时间。源码和补丁不等于实测。只引用安全摘要和程序，没有读取私有 token/SDK payload。

| ID | 原件入口与定位字段/函数 | 时间/层级 |
|---|---|---|
| E00 | [CURRENT_DISPATCH](../plans/project_realignment_20261021/CURRENT_DISPATCH.md)：MERGED_REVIEW_R1、M2-R1-BUDGET-R2、M2-R3-SHORT-WINDOW、成本与调度权限；[PROJECT](../.ops/PROJECT.md) 各 owner 段 | 10-21 调度索引，非运行证据；读取时仍在变 |
| E01 | [CLI README](../scripts/colab_cli_20261020/README.md)：Terminal commands/Environment deployment；[安装源码](../scripts/colab_cli_20261020/Install_Colab_CLI.ps1)：venv 存在拒绝、WSL 路径、pip check | 10-20 来源/源码核对；README 旧 active alias 已过时 |
| E02 | [CPU FINAL_VERIFICATION](../reports/colab_cli_20261020/FINAL_VERIFICATION.json)：observed_at_utc/environment/setup；[环境恢复 V2](../webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/COLAB_ENV_RESUME_V2.py)：freeze_wheels/main；[环境验收](../webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/ENVIRONMENT_ACCEPTANCE_20261020.json)：saved_environment/dependency_versions | 10-20 21:21/21:33；云回执，恢复实现 |
| E03 | [Drive README](../webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/README.md)：Transfer interface/Credentials；[T0 原件](../webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/qualification/t0_20261021_a1/T0_RESULT.json) | 10-21 15:08 T0；README 标题“not yet”过时，正文已有结果 |
| E04 | [Controller 集成](../webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/CONTROLLER_INTEGRATION.md)：T0/T1 contract；[恢复存储参考](../.agents/skills/doastra-colab/references/recovery-storage.md) | 10-21 接口规范，实际采用另看本线 |
| E05 | [CLI_TRANSFER_ATTEMPT1](../webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/CLI_TRANSFER_ATTEMPT1.json)：last_confirmed_uploaded_bytes/error/next | 10-20 21:45，实际传输失败 |
| E06 | [B1 controller forensics](../reports/branch1_t1_controller_forensics_20261021/RESULT_REPORT.md)、[本地 guard 验证](../reports/branch1_t1_controller_forensics_20261021/LOCAL_GUARD_VERIFICATION.json)；原 run/MANUAL_CLOSEOUT 由报告定位 | 10-21 20:32 前后；实际事故+本地修复，因果未知 |
| E07 | [kernel-free 操作](../reports/branch1_t1_kernel_free_20261021/OPERATIONS.md)、[15 项回执](../reports/branch1_t1_kernel_free_20261021/LOCAL_PROTOCOL_VERIFICATION.json)：case_count/cloud_T1_qualification/production_queue_integrated | 10-21 20:46 前；本地真实 child/显式 provider fixture |
| E08 | [protocol.py](../reports/branch1_t1_cloud_qualification_r1_20261021/protocol.py)：immutable/replace_bytes/safe_boundary/validate_request | 10-21 新资格源码，1290/300 为本包值，不是全局默认 |
| E09 | [T1 FINAL_RECONCILIATION](../reports/branch1_t1_cloud_qualification_r1_20261021/FINAL_RECONCILIATION.json)：actual_ReadTimeout_layer/initial_full_chain_pass/renewal_controller_confirmation_complete/release/remote_child_exit | 10-21 21:07 释放、21:11 再查；云部分成功、整体失败 |
| E10 | [V3 lease03 FINAL](../reports/branch1_fresh120_continuation_v3_20261021/leases/03/FINAL.json)：latest_observation.files.QUEUE_RESULT/QUEUE_EXIT；[V4 完整 prestart](../reports/branch1_package_repair_v4_20261021/FULL_PRESTART_REGRESSION.json)：positive/negative；[prestart 源码](../reports/branch1_package_repair_v4_20261021/prestart.py)：validate；[修复解释](../reports/branch1_package_repair_v4_20261021/REPAIR_REPORT.md) | 10-21 18:47 云失败，19:11 前本地修复 |
| E11 | [B1 durable_assignment.py](../reports/branch1_t1_cloud_qualification_r1_20261021/durable_assignment.py)：persist/allocate/reconcile；[主线 helper](../scripts/colab_cli_20261020/allocation_intent.py)：record/allocate_once/reconcile_same_request | 10-21 源码顺序核对；两份实现不能混作同一部署 |
| E12 | [M2-R3 对账](../reports/pusht_m2_collect_v3_20261021/ALLOCATION_RECONCILIATION_001.json)：claim/allocation_receipt_exists/missing_evidence/candidate_ownership | 10-21 20:26，UNKNOWN/no control |
| E13 | [ACT 实现报告](../reports/pusht_act_pool_20261021/IMPLEMENTATION_REPORT.md)、[OFFLINE_VERIFICATION](../reports/pusht_act_pool_20261021/OFFLINE_VERIFICATION.json)：observed_at_utc/actual_array_export/allocation_intent_integration；[export.py](../research/pusht_act_pool_20261021/export.py) | 10-21 20:37，本地 4+4+6 测试，非云资格 |
| E14 | [M2 时钟](../reports/pusht_m2_collect_20261021/PREFLIGHT_CLOCK_DIAGNOSIS.json)：host_before/host_after/sample_age_after；[失败后只读复查](../reports/pusht_m2_collect_20261021/BUDGET_READ_FAILURE_REPRO.json)：returncode/safe_output；[v2 observer](../reports/pusht_m2_collect_v2_20261021/ACTUAL_BUDGET_OBSERVER.json)、[R2 边界](../reports/pusht_m2_collect_v2_20261021/BUDGET_R2_BOUNDARY_CHECK.json)；[controller exit](../reports/pusht_m2_collect_20261021/CONTROLLER_EXIT.json) | 10-21 19–20 时；只读实际与本地边界分开 |
| E15 | [Smol bootstrap](../reports/smolvla_colab_pilot_20261021/BOOTSTRAP_QUALIFICATION.json)：base_python/network_during_test/sha256；[attempt002](../reports/smolvla_colab_pilot_20261021/ATTEMPT002_CLOSEOUT.md)、[attempt003](../reports/smolvla_colab_pilot_20261021/ATTEMPT003_CLOSEOUT.md) | 10-21 上午至12:43；旧三次已关闭，旧等待第三次授权的段落过时 |
| E16 | [Smol S1](../reports/smolvla_s1_env_20261021/RESULT_REPORT.md)：batch 失败、环境、收尾；原 returned/FINAL 等由末段定位 | 10-21 16:33–16:47；云环境成功、组合断言失败 |
| E17 | [Smol R2](../reports/smolvla_s1_r2_20261021/RESULT_REPORT.md)：2/2、配置错误、两份 safetensors 缺失、LOG_MANIFEST | 10-21 17:33–17:47；batch 成功、整体 FAILED |
| E18 | [Smol G1](../reports/smolvla_g1_20261021/RESULT_REPORT.md)、[returned/FINAL](../reports/smolvla_g1_20261021/returned/FINAL.json)；[历史 cast 对应](../reports/smolvla_g1_20261021/loader_diagnosis/HISTORICAL_CAST_CORRESPONDENCE.json)、[dtype 反例](../reports/smolvla_g1_20261021/loader_diagnosis/STRICT_DTYPE_COUNTEREXAMPLE.json) | 10-21 19:38–20:11 云尝试；其后 0 VM 诊断/方案 |
| E19 | [Can C2](../reports/branch3_can_r2_20261020/jit_factorial_v2/FINAL_REPORT.md)：四格、精度误判、预算修复；原 CELL_RAW_AUDIT/RAW_FINAL_VERIFICATION 由文内定位 | 10-21 17:03–17:07 云实测 |
| E20 | [Can C3](../reports/branch3_can_r2_20261020/rtld_local_c3_v1/FINAL_REPORT.md)：LOCAL/maps/MAKE/CLOSE/UNOBSERVED | 10-21 17:57–18:00 云实测 |
| E21 | [Can C4](../reports/branch3_can_r2_20261020/c4_local_prerequisite_entry_r1/FINAL_REPORT.md)：1 control/25 physics/34 render/reset；[RAW_FINAL_VERIFICATION](../reports/branch3_can_r2_20261020/c4_local_prerequisite_entry_r1/RAW_FINAL_VERIFICATION.json) | 10-21 19:29 释放，19:42 报告 |
| E22 | [Can component R1](../reports/branch3_can_r2_20261020/can_reset_component_r1/FINAL_REPORT.md)：publisher 原输出缺口、OBSERVABLE_PRIMER；[LOCAL_FAILURE](../reports/branch3_can_r2_20261020/can_reset_component_r1/LOCAL_FAILURE.json) | 10-21 20:35–20:36 失败；候选解释非云确认 |
| E23 | [Can prepare CLOSEOUT](../reports/branch3_can_r2_20261020/c1_prepare_v1/CLOSEOUT.json)：environment_persisted/stop_request_delay_past_deadline_seconds；[依赖失败日志](../reports/branch3_can_r2_20261020/c1_prepare_v1/received/dependency_revision/run/dependency_download.log)；[repair V2](../reports/branch3_can_r2_20261020/c1_repair_v2/FINAL_REPORT.md) | 10-21 早期云失败与迟期释放；保留旧不完整 |
| E24 | [B1 GPU 验收](../webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/B1_GPU_ACCEPTANCE_20261020.json)、[存储修订](../webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/STORAGE_POLICY_UPDATE.md) | 10-20 历史工程资格/保留政策；不是新六模型或跨 VM 训练恢复 |
| E25 | [项目接口参考](../.agents/skills/doastra-multichat/references/project-runtime.md)：验收要点、逐线训练路径；[COLAB_WORKFLOW_SKILLS](COLAB_WORKFLOW_SKILLS.md) | 10-21 规范与10-20设计文档；后者网页/GPU串行/未provider等旧快照须按新派工覆盖 |
| E26 | [DEPLOYMENT_REPORT](../reports/colab_cli_20261020/DEPLOYMENT_REPORT.md)：Local result/Final verified result，filelock 与远端 traceback/exit0 | 10-20；本机安装前因可能早于21:20，云恢复见21:33原件 |
| E27 | [主线 CURRENT_REPORT](../reports/pusht_round2_20261020_v1/CURRENT_REPORT.md)：Source portability/Captured scientific review/Verified cloud independence；[REMOTE_LIFECYCLE](../reports/pusht_round2_20261020_v1/REMOTE_LIFECYCLE_20261020.json) | 10-20 22时至23:54；具体 collector/只读传输证据，旧 NEXT/网页活动不复活 |
| E28 | [CLI_DIAGNOSIS](../reports/host_cli_diagnostic_20261021/CLI_DIAGNOSIS.md)：实际核验/凭据传播机制；[规范可靠性结果](../reports/colab_skill_reliability_20261021/RESULT.md)：Verification and limitations | 10-21 较早诊断；11离线检查不证明实际网络I/O可中断或断电自释放 |

更早前因：本地 Smol 0.8.0 完整加载与 BF16→FP32 历史资格、旧 ACT 行为与旧 B1 base30 数据仅用来限定兼容性/来源，不算本窗口新增学习结果。其引用经 G1/现有验收索引追溯，未在本次重跑。

本版阅读覆盖：当前规范/调度、CLI/Drive 接口与关键分配/协议/prestart 源码、上述结果/失败回执和定位日志；不是所有 runs/轨迹或所有原始 tensor 的全面复算。大型 tar/权重/数据未解包，provider 小对象未重新联网下载，SDK 库安装目录未重新遍历，未访问禁止的 doastra 目录或修改 lerobot。部分主张明确来自 owner 报告，不能替代其原件独立重算。E09、E12、E18 分别限定续期确认、分配 UNKNOWN 和 strict dtype 证据边界，后续复用资格须核对应原件及新版本增量。

需要持续纠正的旧结论：早期“Drive 尚未验收”已被 T0 覆盖；“R2 0 batch”已被真实 2/2 覆盖；“processor 未恢复”已被 G1 五文件门覆盖；“全部 T1 PASS”“strict loader 已修”“Can 完整动作资格 PASS”“M2 0 分配”“退出就是 OOM”均无当前充分证据。长期新方法有效性、学生闭环能力与完整无人值守云恢复/释放仍不能由这些工程结果宣称。
