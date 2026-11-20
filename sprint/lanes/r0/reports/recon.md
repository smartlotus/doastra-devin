# [sprint/r0] 环境侦察报告（只读）

R0 会话 devin-92ec94674119467aba5aaf2220382ff3，侦察时点 2026-11-20（UTC-8 午后）。
规则遵守：未启动任何训练/仿真/评测，未创建或停止 Colab 运行时，未审计旧证据。

## Q1 Colab 现状

- **余额**：197.47 CCU（`/tun/m/ccu-info` 实测，B/PUB 线 2026-11-20 14:2x UTC 只读核实）。活动运行时 0 个（`/tun/m/assignments` 返回 `[]`）。T4 合格（`T4_QUAL.json`：Tesla T4 15 GB，驱动 580.82.07，CUDA 13.0，PyTorch 2.14.1+cu130，Python 3.13.16）。
- **新对话最短命令序列**（凭据：用户级密钥 `DOASTRA_COLAB_TOKEN_JSON`，已含 openid/userinfo/cloud-platform/colaboratory/drive.file/drive.readonly 七个 scope，2026-11-20 签发）：

```bash
pip install google-colab-cli==0.7.4   # 锁定版本见 scripts/colab_cli_20261020/requirements-cli.lock
mkdir -p ~/.colab && printf '%s' "$DOASTRA_COLAB_TOKEN_JSON" > ~/.colab/token.json
colab --auth=oauth2 && colab usage && colab sessions
```

- GPU 型号/每小时消耗：T4 实测可用；其余型号与单位价格未逐一枚举——UNKNOWN（未查询分配目录的全部 SKU，只读任务不做推断）。

## Q2 其他使用者

- 原 Windows B 线负责人主机 omen-lotus（Tailscale 100.88.24.70）：**离线**，Tailscale 最后在线约 4 小时前（2026-11-20 早间），SSH 超时。此前按封存合同应执行的 root 04–08 因该机离线而无法发车——这是当前唯一已知的预约消耗项，机器上线前不会产生消耗。
- `devin/SCHEDULE_GATE.json`：`state=disabled, generation=0, max_rounds=0`——本仓库无计划唤醒。
- 无任何自动化会在未来两周自动消耗额度。新开的 PUB/ARM 线按协议"需要 GPU 时再开、用完即释放"。

## Q3 SO100 PushT 原生环境（Colab）

- 最近一次成功原生运行：A02 原生资格族（`doastra_ab_a_a02_native_20261110_006`、`a2_native_20261113_002`/`014_003` 归档）与 B 线今日 Colab 交付 `COLAB_NATIVE_PREFIXES_EXACT`（fte256-s2/fte384-s2 端点，原生前缀精确复现）。
- 入口：`extensions/manipulation_lab/`（`python -B -m manipulation_lab`）；college CLI 云端检查脚本 `scripts/colab_cli_20261020/cloud_check_collection_environment.py`。恢复输入走 Drive 归档（见 Q4）。
- lerobot/MuJoCo 版本与渲染后端：归档内固定，Devin 本机未安装复算——UNKNOWN（需 ARM 线 S1 在 Colab 恢复时读取归档内 `requirements`/环境清单；T4_QUAL 记录的是 Colab 侧 torch/cuda，不含 lerobot 版本）。每控制步实测耗时：UNKNOWN（未找到按控制步计时的回执字段）。
- `MUJOCO_GL=egl` GPU 渲染：UNKNOWN（T4 上有 NVIDIA EGL 库可用性未实测；历史 render profile 交付为 94 B 探针占位）。

## Q4 资产清单（Drive/Kaggle 标识）

| 资产 | 位置与标识 | 字节数 | 读取方法 |
|---|---|---|---|
| G05 教师 | Kaggle 私有 `lotus30/doastra-ab-a-g05-teacher-input-20261107-001/2` + Drive `ab_a_teacher_20261108_d7ce78c8e2ee.tar` (`19fEsVvJL72OqA6ZZQA4JFLkjXbnOJsiX`，SHA db77f724…) | 1,066,270,720 | Colab 挂载 Kaggle 数据集或 Drive 流式 |
| 历史 ACT 权重（2026-08-27） | `doastra_act_055..062` 归档组（INVENTORY 8 项，含 059=367 MB）+ `act-time-case001-checkpoint` (`1684WbwMD8v_…` 206 MB) | ~850 MB 合计 | Drive file_id 下载（drive.readonly 已覆盖） |
| 历史 Diffusion 权重 (so100-pusht-diffusion) | UNKNOWN——DRIVE_INDEX/普查未见同名条目；可能在 `act_g`/`data192` 大组内，ARM 恢复时按归档清单定位 | — | — |
| FTE 头 6101/6102 | `doastra_ab_a_a02_fte_parity_20261110_001` (`1kYHbl0XA1YyMNRd53WuuPiPlrJpHHruL`) | 41,588,911 | Drive file_id |
| 仿真专家代码及依赖 | `doastra_ab_a_a02_native_20261110_006` (`1C50dqPL44h-VShP3rNk69i7Ahl1DQsG0`) 等 a02 原生包 + `manipulation_lab` 源码在仓库内 | 33 KB + 仓库内 | Drive + git clone |
| 96 条示范原始数组 | recovery NPZ overlay：`1RZF2AZUU768d9cm4wvyRmo8aSUG5ox3c`（480 个 npz，50,133,419 压缩字节，sha d1102e11…） | ~52.5 MB 解压 | Drive file_id，参考 `devin/evidence/ARTIFACTS.md` 恢复流程 |
| 历史人工示范 `so100-pusht` | UNKNOWN——索引内无同名条目；可能在未展开大组（`data192`/`b1train`）中 | — | — |

## Q5 复位分布（`extensions/manipulation_lab/src/manipulation_lab/env.py`）

- 物体位姿：默认 `[0.24, 0] + U(-8, +8 mm)`（x,y 各自均匀），可传 `object_xy` 钉死。
- 目标位姿：默认 `[0.24, 0.065] + U(-8, +8 mm)`，可传 `goal_xy` 钉死。物体与目标必须相距 ≥45 mm。
- T 形块：`spec.cube_half_size` 的立方体（半边长值在 spec 中，本次未读到具体数字——UNKNOWN，但判据容差 15 mm/5° 已确认）。
- 工作空间：存在开发工作空间边界检查（复位与动作越界抛 `Reset/Action leaves the development workspace`）；具体边界数值未在时限内定位——UNKNOWN。
- 动作包络：`target + action[:3] * spec.max_delta`，越界拒绝并记录原因。
- 历史示范里目标位置是否变化：训练数据多样性证据（PLAN §2）记录"训练集含原位与 +30 mm 两种目标"的条件存在，即历史上做过含目标位置变化的训练集；纯人工示范集本身的目标分布 UNKNOWN。

## Q6 旧原始数据可达性

- `smartlotus/doastraforgpt` 的 `codex/recovery-plan-20261118` 分支：**可读**（本会话 git 凭证 `git ls-remote` 实测返回 HEAD `74363c3e…`）。云端新会话同属本 org、同一 git 授权链，默认可读；`runs/` 下 JSON/NPZ 直接 checkout 即可。无需额外用户授权。

## Q7 仓库体积

- `check_bundle.py` 冒烟全过（7 tests OK）：tracked_payload_bytes=149,492,867（9,692 文件），预算 175 MB → 余量约 25.5 MB，环境构建可通过。

## Q8 公开基准依赖

- 本 VM：Python 3.10 系统版 + uv 可拉 3.11+；磁盘空闲 ~80 GB；pip 安装 `gym-pusht`、`lerobot` 可行（未实际安装，只读任务不装包——但磁盘/版本无阻塞）。
- HF 元数据（匿名 HTTP 200 实测）：`lerobot/diffusion_pusht`、`lerobot/vqbet_pusht`、数据集 `lerobot/pusht` 均存在、可匿名获取。权重未下载（符合任务书）。

## 已知限制汇总

UNKNOWN 项共 5 处（Q1 SKU 价目、Q3 lerobot/MuJoCo 版本与逐步耗时与 EGL、Q4 diffusion 权重与 so100-pusht 数据集 Drive 标识、Q5 边界数值与人工示范目标分布）——均需 ARM/PUB 在 Colab 恢复归档或展开 Drive 大组时补齐，已在对应行注明原因。
