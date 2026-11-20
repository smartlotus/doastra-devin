# CubePlace R2 adapter：当前实现与边界

## 最新独立训练与导入

用户直接要求当前服务器训练后，另立base30独立run，原配方/seed886101/固定10000更新已实际完成（993.350秒），45MB推理包回传，本机实际ACT张量加载及CPU前向兼容性PASS。完整回执和边界见 `../B1_TRAINING_DELIVERY.md`。完整30/120配对实验仍受120数据和合同门约束，未解除。原T4已确认释放；未做闭环评测/学生能力判断。

## 最新真实Colab验收（2026-10-20）

固定v2包/原T4/Python3.13.15/Torch2.10cu128已实际通过两进程ACT保存恢复：3次工程更新、正式0，累计42.0316秒，model/AdamW/sampler/RNG/stats/recipe和指标全部一致。原始回执和日志已通过CLI下载并验ZIP哈希，见 `../observations/B1_GPU_ACCEPTANCE_20261020.json`。
仅对该固定v2包和相同平台成立；当前源码树后续新增helper不自动继承原basis资格。没有VM回收迁移、六模型正式训练或闭环评测证据。以下CPU开发记录保留为历史范围，后文未测GPU项由本节最新实际结果更新。

## 已实现

- 新 schema `doastra.cubeplace.round2.v1`，与 PushT schema 和原 `training-dose-v1` 分开。
- 原 base30 的 ID、顺序、stats、fit_ids 和 hash 保留；validation、历史 test 的 root/group 元数据隔离。test 数组没有打开。
- 扩量缺口90条显式 NOT_COLLECTED，root/episode_id 均 null。没有用切窗、复制、验证集或历史 test 补齐。
- 精确保留原 ChunkDataset、normalize、模型/RNG函数的 AST；新 portable 视图只替代原 Windows 路径依赖，不修改源文件或旧 profile 校验。
- 双 RGB128、6q + reset已知goal2维 + strict-past accepted-xyz memory3维；4维动作，H16预测/H4执行，10Hz、最大8mm delta，正gripper闭爪。
- 模型仍为随机ResNet18、ACT dim128/heads4/encoder2/decoder1/latent16/dropout0/KL10；AdamW 1e-4 / weight_decay1e-4，batch4，final10000，无AMP/scheduler/梯度累计。
- SamplingStream沿用旧 episode→frame uniform、seed+1 的独立RNG及完整采样轨迹；不共享主线的三路采样器。
- 正式构造入口先检查120完整、三seed、六模型合同；当前未满足，构造前拒绝。没有调用旧 development_only 入口，也没有移除其1000更新/600秒限制。
- 新设备能力函数对 Tesla T4 名称不误拒；只有纯函数fixture通过，实际云端GPU资格尚未通过。

## 当前 CPU 证据

`../b1_r2_preparation_v1/CPU_RESULT.json`：156个原训练/验证特征文件大小/内容hash及形状检查，base30统计再算匹配；3条真实训练轨迹的起点/中点/尾端共9个动作锚点，与当前原实现的全部batch字段逐项完全相等。原/新均按mmap读取RGB。原始源侧科研审计由R1既有证据承担，本次不重算R1的20开发/30训练谓词。

本次实际读取缓存数组是为了验证新接口；未访问test数组、物体Truth/接触/phase作为特征，也没有重新采集。CPU_VERIFY耗时是该命令自启动后的实测时间，不是整轮开发会话的CPU活动预算验收。

## 尚未实现/验证

- 源端原始收据/manifest/trace/cache的白名单导出链及独立worker已实现；v2固定包221资产、30train/9validation/0test数组在全新目录通过来源绑定及合法特征验证。原R1科研成功谓词未重算。
- 90条扩量示范尚缺；当前工程源视图不是可上传的完整120正式数据包。
- 本机worker的两进程资格、完整状态、拒绝重跑及累计预算路径仅用合成CPU模型验过；没有实际ACT/GPU/原生控制/physics/render结果。
- `COLAB_B1_QUALIFICATION.ipynb` 已提供默认prepare、固定run两进程资格及诊断下载；本机实际执行了解包/数据校验/prepare与拒绝被篡改路径，尚未在Colab执行。
- worker包含120完整数据、六模型顺序、实际同平台资格及CU门；推理导出/导入尚未串通，正式预算尚未测得。
- 当前已交给用户的COLAB_ENV_SETUP环境归档保持原内容/原SHA，本模块未被追加进那个已发出的环境包。

v2数据包冻结早于公共wheel冻结器修复。包内旧helper自洽且不用于训练/恢复时安装环境；不要替换其文件破坏归档身份。云端使用V2恢复脚本先完成环境，再由隔离Python从固定包内执行worker。

## 精确下一步

1. 用户的Linux环境安装结果回来后，用固定v2数据包和Notebook做B1真实数据资格（总活动最多300秒、实际预定3次工程更新，不能充当正式效果）。
2. 完成推理导出/本地导入，并由本线owner生产/核验新90条示范；当前不具备120完整数据。
3. 120数据、完整平台/资源合同齐备后才允许六模型final10000；保持旧run、R1 STOP和其他owner任务不变。

