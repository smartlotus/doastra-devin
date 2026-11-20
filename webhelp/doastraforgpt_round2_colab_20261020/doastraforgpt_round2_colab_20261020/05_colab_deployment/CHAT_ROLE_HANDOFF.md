# Colab 第二轮对话分工与交接草稿

观察日期：2026-10-20。此文件记录当前部署对话的职责和交接内容。用户已明确授权将环境修复/成功回执发送给主线对话，该消息已发送；下述其他支线分工仍是草稿，未向其他支线派发。旧任务的STOP、冻结身份和科学边界不改变。

## 当前事实

本对话负责05_colab_deployment中的云端训练代码、跨平台数据适配、来源导出、checkpoint保存/恢复与部署验收。科学假设、任务合法输入、数据采集和原生闭环评测仍由各线原执行对话负责。

已只读核对这些对话：
- “🧩 doastraforgpt｜长期研究与论文产出”：刚收到用户“用终端CLI连接部署Colab”的新请求，正在准备CLI/WSL接入；不能继续假设它只在做清单汇报。
- “支线最新”：历史CubePlace执行所有者；最近一轮引用了Can计划进行全局清单汇报，不能仅凭最近引用的路径推断已经转移科学任务。
- “支线02”：历史CubeLift执行所有者。
- “支线03”：历史Can执行所有者；最近一轮引用了CubeLift计划进行全局清单汇报。

## 推荐固定分工

| 对话 | 负责 | 交付给本对话 |
|---|---|---|
| 本对话 | 公共Colab环境、各线离线训练adapter/worker、数据白名单导出、状态与恢复、Drive完整性、训练产物回收接口 | 可运行固定源码包、验收和预算回执 |
| 主线长期研究对话 | 继续新接到的CLI连接任务；PushT新原生数据生产路线/96合格示范/24嵌套选择，以及主线闭环评测 | CLI会话身份与资源、PushT来源/数据/统计/模型/评测合同 |
| 支线最新（CubePlace） | 核实旧base30与新来源合同等价；准备新增90条或新120条；本地开发/确认评测 | 同源120、base30、fit_ids、source/label/array哈希、评测roots与原生资格 |
| 支线02（CubeLift） | 消费CubePlace同一父轨迹，计算抓取、举起、稳定保持、放置阶段指标 | CPU分析器/逐父root表；不另训一组六模型，不重跑关闭的旧RGB路径 |
| 支线03（Can） | 新平台原生/RGB/动作时序资格、180/20官方切分和合法输入，冻结Can训练配方/holdout | 合格视觉数据、7维动作映射、合法q/RGB、45/180合同；不把71维真值直接给学生 |

各线继续自己既有的网页科学规划/审议，独立SmolVLA仍人工控制。GPU/渲染按实际资源队列调度；不让两个对话同时写公共训练代码或控制同一个云作业。

## 给其他对话的共同交接要求

请限定到本线的数据/任务语义与评测准备，集中训练实现由当前Colab部署对话维护。不重复开发05目录的安装器、checkpoint系统和训练worker。提交：
1. 当前合同、来源/教师/场景/控制频率/相机/合法特征与动作语义；
2. episode/root/group、train/validation/holdout划分，accepted/failed/unknown/not_run完整计数；
3. 嵌套剂量名单、train-only fit_ids和stats hash；
4. 文件白名单、原始manifest/episode receipt/trace以及派生NPY的hash映射；
5. 冻结模型/优化器/更新/batch/seed/端点与有限预算，未确定项明确标缺失；
6. 本地闭环评测入口和任务专有成功判据。

## 给CLI接入对话的即时修复信息

当前浏览器T4环境路径 /content/doastra_round2/env_attempt_01 已通过CUDA内核/ACT导入和Drive提交验收，索引 observations/ENVIRONMENT_ACCEPTANCE_20261020.json。原freezer错误地扫描wheel内所有嵌套dist-info，遇setuptools80.10.2的13份METADATA时误拒，已用同版本真实wheel复现。正确做法是只选顶层<distribution>.dist-info/METADATA。

修复脚本 COLAB_ENV_RESUME_V2.py 已成功完成用户原环境恢复；不需要再运行。原payload是env_payload_68b79db1c8a32045，原1.2MB环境tar保留原SHA。可复用Drive归档 /content/drive/MyDrive/doastra_round2/environment/linux_cp313_33fd64f0cedd5373_461a04f0.tar，SHA256=2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f。核对后走restore，不再次用旧解析器build。

CLI当前是独立CPU会话 doastra-cli-env-20261020，Python3.13.16，Drive挂载等待授权，预安装检查拒绝后尚未开始环境安装；原T4未被控制。两个venv不共享，账户CU和Drive容量共享。主线负责其CLI命令，本对话负责05目录代码/数据/恢复包；公共训练代码以本对话稳定快照为准，正式训练仍受数据/GPU恢复/预算门限制。CPU新平台不得继承T4训练恢复资格。

## 当前部署实况

- 最新：用户明确要求本部署对话也使用CLI。原有T4已命名 `doastra-r2-b1-cubeplace-t4-20261020` 并登记归属，未新建VM；原endpoint `gpu-t4-s-kkb-ass1a1-33vskq9dz5vln`。主线CPU restore按其最终结果已完成并释放。当前另一个CPU endpoint归属未确认，本对话没有控制它。
- B1已实际完成两独立进程ACT完整状态恢复：3工程updates/正式0，42.0316秒，所有字段/指标一致，3代完整状态Drive提交。`observations/B1_GPU_ACCEPTANCE_20261020.json`、`observations/b1_cli_20261020T135741/` 已下载原始回执/日志，不能推广为主线资格或学生学会。
- 主线：工程代码已实现；正式新96数据与真实GPU恢复未齐。
- CubePlace：base30/validation9共39来源链已绑定；约345MB资格包已在全新目录验证，不访问原Windows数据/模型树。前台worker与两进程恢复已做合成CPU控制路径验证；真实ACT GPU仍未运行。90条扩量示范缺失。
- Can：专用训练后端未实现，原生视觉/动作资格尚缺。
- 当前没有本对话启动的正式训练。不能把本机测试、语法检查、来源导出或云端导入当作学生学会。

