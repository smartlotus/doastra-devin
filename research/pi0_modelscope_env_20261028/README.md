# Pi0 ModelScope AMD 环境准备（2026-10-29 修订）

本次实例由用户关闭；正式训练仍为 0/250。云端曾观测到 gfx942、约192GiB显存、Python3.12、Torch2.12/HIP7.2。原预检保留 QUALIFICATION_FAILED：系统 pip check 缺 pycairo。独立 Torch2.10/ROCm7.1 安装在1200秒后超时，留下约2.097GB partial。详细复盘见 reports/pi0_modelscope_amd_20261028/LESSONS_20261029.md。

## 下次使用顺序

1. 上传完整源码 bundle 并解压。使用包内 `research/pi0_modelscope_amd_20261028/bootstrap.py` 作为终端入口；不再经CDP粘贴长base64。它只执行网络检查和原系统预检，不会安装或启动训练。
2. 配置真实关键文件的短探测，不以网站首页可达代替大文件链路可达。默认源列表仅供诊断，只有包含 `kind: artifact` 的必需源且Range/长度正确才会PASS。实际候选Torch镜像、ModelScope权重及数据分片端点都需加入；不存在已验证可用的国内ROCm镜像承诺。
3. 从审查过的完整wheel报告先缓存，再离线安装到新venv。禁止默认继承系统包；`environment.py prepare` 现在必须显式 `--existing-venv`。已有失败安装目录保留，安装必须使用新目录；缓存允许复用已验证文件和同身份partial。
4. 用独立环境实际通过HIP/BF16、完整依赖、原模型源码身份检查，再进行原资格门和训练。系统缺pycairo不再通过继承带入新venv，但原失败不能改写为PASS。

网络配置示例（URL和精确字节数必须来自实际文件元数据）：

```json
[
  {"name":"torch-wheel", "url":"https://HOST/EXACT.whl", "kind":"artifact", "expected_size":5383622616, "required":true}
]
```

```bash
# 在云端上传并解压的bundle目录执行；network.json必须覆盖本次所有关键源。
python -B research/pi0_modelscope_amd_20261028/bootstrap.py --bundle-root "$PWD" --run /mnt/workspace/pi0_setup_002 --network-config /mnt/workspace/network.json

# wheel报告使用pip report的install[]结构，逐项固定name/version/url/sha256，download_info.size可选。
# 不能使用未审查报告；SHA只保证字节身份，不自动证明来源可信或版本相容。
python -B research/pi0_modelscope_env_20261028/cached_install.py --report /mnt/workspace/reviewed_wheels.json --cache-dir /mnt/workspace/pi0_cache

# 先做不下载的空间准入；报告中的每个 install 项应带 reviewed `expanded_size`。
# 缺少任一展开尺寸返回 UNKNOWN/退出码2。仅执行诊断，不会自动启动下载。
python -B research/pi0_modelscope_env_20261028/cached_install.py --report /mnt/workspace/reviewed_wheels.json --cache-dir /mnt/workspace/pi0_cache --space-preflight

# 显式离线安装：新Linux venv，include-system-site-packages=false；失败保留，不原地重试。
python -B research/pi0_modelscope_env_20261028/cached_install.py --cache-dir /mnt/workspace/pi0_cache --venv /mnt/workspace/pi0_stack_002
```

安装前核对所有wheel SHA，统计ZIP实际展开尺寸，要求“2倍展开尺寸+1GiB余量+3GiB底线”的可用空间。pip使用本地file URI、`--no-index --no-deps --require-hashes`，然后在独立venv运行pip check。安装成功仅是PACKAGES_INSTALLED_NOT_HIP_QUALIFIED。尚无完整、已在Linux验证的ROCm/LeRobot依赖wheelhouse；固定LeRobot/Transformers VCS身份仍需原审计，不用普通stock Transformers替换。

## 断点、预算和直连

`resumable_download.download` 强制SHA，可选精确size，默认每次300秒/最多16GiB，流式读与磁盘底线检查。`download_pi0_base` 固定ModelScope revision、14,005,618,584字节及已有SHA，不回退HF/latest。URL必须由实际ModelScope文件元数据提供；本机未下载权重。

网络传输先使用无应用代理的标准HTTPS；仅在打开连接时遇到直接或URLError包装的WRONG_VERSION_NUMBER，回退到仍校验证书和主机名的TLS1.2。两次连接共用原timeout预算；证书错误、其他SSL错误及响应正文读取错误不触发自动重连。该回退不改变系统VPN/TUN路由，也不关闭TLS验证。

只有严格匹配的206/Content-Range/ETag才追加。200忽略Range、ETag变化、异常416、截断或hash错误均保留原partial；完整partial在请求前校验并提交。partial无元数据不能自动采纳，因此旧pip临时文件不自动视为可信缓存。模型/数据都只放云端持久存储，不放本地电脑。

网络探测每源最多64KiB、1..8源；bootstrap给整个网络阶段90秒硬上限。吞吐估计包含握手，只能粗估，不能据此保证14GB权重耗时。下载read1之间检查时间，socket超时默认15秒；DNS/建连可能受OS影响，运行大下载时必须配外层进程上限。缓存CLI总下载时间默认600秒、总完整文件最多16GiB，不把该阶段预算当作新实例的总资格预算。

HTTP使用空ProxyHandler，绕过当前Python进程的代理配置；不能绕过VPN的系统路由/TUN，不改全局VPN设置。必须在目标云端重新验证国内直连。探测/下载日志只保留域名或URL摘要，不落签名查询凭据。

同一cache文件只允许一位writer。正常异常释放 `.lock` 并保留partial；硬kill/重启可能留下锁。恢复前人工核对旧进程确已退出及目录身份，归档锁后才再运行，不能按锁年龄自动删除。bootstrap日志落盘，可在浏览器重连后读取BOOTSTRAP.json/network.json；未实现脱离Jupyter终端会话的守护服务，不能把状态文件当作进程存活证明。

## 原环境审计工具的边界

`environment.py` 保留 prepare/dry-run/audit/install 的原始源码和版本校验。prepare只接受合格独立HIP venv。其旧resolver仍引用固定GitHub VCS与PyPI来源，不是已完成的国内离线闭环；当前bootstrap不会自动进入它。只有完整依赖/源码缓存及网络预算准备好后才能使用，不能绕过版本上限或伪造direct_url元数据。

LeRobot0.4.4固定源码要求torch>=2.2.1,<2.11.0；系统Torch2.12不合格。Torch2.10/ROCm7.1是待云端验证候选，硬件架构相同不保证驱动兼容。训练参数、原native49+prefix6、Base12及250更新合同保持不变。

本地验证用loopback HTTP服务器、真实pip dry-run合成wheel与标准库fixture；不导入Torch、不安装全局包，不证明云端镜像可达、驱动兼容或训练成功。

## 固定源码的离线准备（本地实测）

新增 `offline_source.py`：从已取得的真实 bare Git 仓库生成独立源码工作树，要求完整固定 commit、HEAD 精确匹配和 clone 前后 fsck；目标必须不存在，失败目录保留。使用 `clone --local --no-hardlinks --no-checkout` 后 detached checkout，避免 pip 自动添加 `--filter=blob:none` 时与浅仓库交互造成重复获取。Git 设置仅作用于子进程，禁止网络协议，跳过 LFS 测试资源。

```powershell
python -B research/pi0_modelscope_env_20261028/offline_source.py --repository .runtime/pi0_amd_sources_001/transformers.git --destination .runtime/pi0_amd_sources_001/transformers-new-checkout --commit dcddb970176382c0fcf4521b0c0e6fc15894dfe0
```

两个固定源码仓库及六个冻结文件已在 Windows 上实测核对。这个工具只准备源码，不安装包，不生成或伪造 pip direct_url.json，也不满足 Linux/AMD 环境资格。pip 原 URL 的离线安装桥接仍未验收；不可将源码工作树直接冒充已安装环境。源仓库ZIP、依赖wheelhouse和权重仍不包含于 r6 代码包。

离线源码安装桥接已通过真实Windows CP311试验：`offline_git.py` 将已固定URL的clone/fetch映射到真实本地仓库，保留pip原始请求的来源与commit，不改写direct_url.json。见 `reports/pi0_modelscope_amd_20261028/OFFLINE_INSTALL_VALIDATION_001.json`。此结果不含依赖安装，Linux launcher及目标环境验证仍待完成；上一节“安装桥接未验收”描述已被该限定范围的实测更新。

## Linux CP312 候选依赖闭包（本地验证）

`resolve_linux.py` 使用固定源码安装生成的静态 metadata、官方 ROCm wheel metadata 和 CPython 3.12 Linux 标记，运行 uv 解析得到 103 个包的候选 requirements。它只解析，不下载或安装 Torch/ROCm。`pynput` 的 `evdev` 没有可用 wheel；已在 WSL Ubuntu 24.04、CPython 3.12.3、GCC 和 Linux input headers 下从 SHA 固定的 `evdev-1.9.2.tar.gz` 构建并导入，生成 wheel SHA `b8ecd2c0d6065fc4d7edc01e3daca1d4b1cdd7de793c0dc7bea6af99b83934e4`。

证据：`LINUX_DEPENDENCY_CLOSURE_001.json`、`LINUX_DEPENDENCY_RESOLUTION_003.json`、`EVDEV_BUILD_001.json`。解析时宿主 uv 没有 CPython 3.12.13，因此显示了使用 3.11.5 生成 build metadata 的警告；当前锁要求 only-binary，未执行源构建。完整 Torch、TorchVision、Triton wheel 的目标字节身份仍需取得，尤其 Triton 只有 `.metadata` SHA，不能用于 wheel 校验。

## 当前云端准入结论

`DEPLOYMENT_GATE_001.json` 明确记录当前决定为 `HOLD_NO_CLOUD_START`。源码来源和 Triton 字节身份已通过；候选 Linux 依赖解析通过。但 Torch/TorchVision 完整 wheel 尚未在本地取得并核验，TorchCodec/FFmpeg/OSMesa 与 AMD HIP/Pi0 资格尚未在目标实例实测，因此现在启动会把计费时间用于未完成的安装诊断。正式训练更新数仍为 0。


## 准入条件修正

DEPLOYMENT_GATE_002.json 取代001的循环前提：目标AMD/HIP/Pi0验证在实例启动后的有界资格阶段执行，作为正式训练条件。无需把5GB Torch保存到本机；可在目标持久存储下载并验证完整SHA。当前真正的准备缺口是完整103包获取清单与源码安装流程集成。TorchVision已通过整包内存下载、SHA及ZIP验证，见TORCHVISION_FULL_VERIFY_001.json，未安装。


## Linux 离线源码安装入口

`offline_source_install.py --python /path/to/isolated/bin/python --repositories /path/to/bare-repositories --run /path/to/new-attempt` 用已固定的 lerobot.git、transformers.git 安装源码。先装齐二进制依赖、evdev及build工具。入口限制Linux CPython3.12、非继承venv；实际pip生成provenance后核对commit，再执行pip check。180秒安装超时只终止自己创建的进程组。6项边界/适配测试通过；该Linux入口尚未目标执行，不能作为HIP或训练资格凭据。

## 2026-10-29 网络门禁修正（本地实测）

旧 `network_config_20261029.json` 把 HF 的 commit `6e245399…` 直接当作魔搭 revision，实测 `repo/files` 与 `resolve` 均 404，会让下一次 bootstrap 在任何安装前必然 BLOCKED。已核对：

- 魔搭 `lerobot/pi0_base` 的不可变 commit 为 `28c2fce214fd3fedbf0691bb1023705578460968`（2026-10-12）；其 `model.safetensors` 为 14,005,618,584 字节、SHA-256 `8229fd9a…`，与冻结 HF revision 的权重逐字节一致；`config.json`、两个 processor JSON 与 README 也逐字节一致。证据见 `reports/pi0_modelscope_amd_20261028/BASE_ARTIFACT_IDENTITY_001.json`。
- 新配置 `network_config_20261029_r2.json` 用该 commit 钉死权重与 config，并把真实 wheel 主机（`files.pythonhosted.org`、`download-r2.pytorch.org`）纳入必需 artifact 探测；100 个 wheel 中 97 个来自 files.pythonhosted.org，3 个来自 pytorch.org，原 tuna 索引不是真实依赖主机。
- artifact 门禁现在接受两种合法响应：206 + 精确 `Content-Range` 总量，或 200 + 精确 `Content-Length`（后者只是失去断点续传，仍证明字节身份）；尺寸不符、HTML 或畸形 Range 仍然 BLOCKED。
- 本机真实探测 7/7 通过（`LOCAL_NETWORK_PROBE_002.json`）。这只证明 URL、大小与 Range 语义正确，不证明魔搭 AMD 实例可达。

## 下次实例调用入口（用户启动后执行）

目标镜像为 AMD ROCm / CPython 3.12 环境。上传 `research/pi0_modelscope_amd_20261028/` 与 `research/pi0_modelscope_env_20261028/` 两个目录后，在实例终端执行：

```bash
cd /mnt/workspace/pi0_bundle
python -B research/pi0_modelscope_amd_20261028/bootstrap.py \
  --bundle-root "$PWD" \
  --run /mnt/workspace/pi0_setup_003 \
  --network-config research/pi0_modelscope_env_20261028/network_config_20261029_r2.json
```

只读取同一 `pi0_setup_003/BOOTSTRAP.json` 和 `network.json` 判断结果；连接中断后不要换 run 名称、不要重复启动。只有 bootstrap 网络门禁和系统预检通过，才继续目标依赖缓存、隔离安装、原生 Pi0 资格和正式 250 update。该入口不会自动启动实例、不会自动绕过验证码，也不会直接开始训练。
# Integrated 103-package setup (setup_chain)

`setup_chain.py` joins the fixed 100 remote wheel report, the SHA-pinned local
evdev wheel, and the two fixed Git sources. It defaults to a read-only plan:

```sh
python -B research/pi0_modelscope_env_20261028/setup_chain.py --assets setup_assets
```

The portable assets root contains `remote_wheels.json`,
`wheels/evdev-1.9.2-cp312-cp312-linux_x86_64.whl`, and
`repositories/{lerobot,transformers}.git`. Plan verifies the exact report and
evdev hashes, fixed repository HEADs, and `git fsck --full`; it creates no setup
directory and makes no network request. Individual `--report`, `--evdev`, and
`--repositories` overrides support the original project paths.

Execution is explicit and requires Linux CPython 3.12:

```sh
python -B research/pi0_modelscope_env_20261028/setup_chain.py \
  --assets setup_assets --execute --attempt /scratch/pi0-setup-001 \
  --max-seconds 1800 --stage-seconds 600 --max-bytes 17179869184 \
  --stop-path /path/to/scoped/STOP
```

The fresh attempt owns its wheelhouse, isolated venv, logs, and receipts.
Execution caches 100 verified remote wheels plus the local evdev, installs
101 binary wheels with `--no-index --no-deps --require-hashes`, then installs
the two pinned VCS projects through the existing offline Git adapter, verifies
their real provenance, and runs the final `pip check`. The binary stage receipt
explicitly says source installation and pip check are pending. Its standalone
installer still runs pip check by default.

Setup wall time and each subprocess stage have independent finite limits,
separate from any experiment budget. Nested installers inherit the phase's
owned Linux process group, so timeout cleans up that phase's descendants.
`STOP` in the current working directory, in the attempt, or at an explicitly
supplied path prevents the next stage. A request during a stage is honored
after that bounded stage; it does not claim an immediate interrupt or resumable
partially installed venv. Failures preserve `FAILED.json`, logs, wheel files,
and any venv; choose a fresh attempt for another installation. Existing
attempts are rejected and no STOP is deleted.

The 3 GiB reserve and binary expansion admission remain enforced. No model
weights, HIP probe, native replay, training, provider launch, or global install
is performed by this setup chain. Its successful receipt qualifies package
provenance and pip dependency consistency only.

