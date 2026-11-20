# Manipulation lab：第一批开发验收

日期：2026-09-22。阶段：独立环境与仿真专家可行性。**本批完成，不等于整个多任务研究或学生训练完成。**

## 交付

在 `extensions/manipulation_lab` 实现了原 SO100 系列机械臂的 CubeLift / CubePlace。新 Python 包、虚拟环境、依赖锁、MuJoCo 资产副本、缓存、运行和报告均独立；没有注册进原 PushT/N9，也没有修改原项目控制入口。

动作是末端三维增量加夹爪控制。使用五个手臂关节执行器与 Jaw 执行器；原 mocap weld 在新场景中移除，方块只受物理接触/重力，不使用吸附、焊接或每步强行改位姿。保留原始 Apache-2.0 资产、来源说明及 21 个文件的校验记录。

实现了专家状态机、真实抓取历史与释放稳定性判据、双相机 RGB 和本体状态、T/T+1 对齐原始轨迹、有限开发预算、单写者控制、同路径步级恢复、源码归档和从原始轨迹复核结果。CLI 只提供开发预演，未提供正式 collect/train 命令。

## 实际验证

| 验证 | 实际结果 | 证据 |
|---|---|---|
| 自动测试 | 20 tests，全部通过，无跳过 | [tests_final.log](tests_final.log) |
| CubeLift 固定种子 | 710000–710009，10/10 成功，0 技术失败 | [原始运行](../../.runtime/rehearsals/lift_fixed10_v1/manifest.json) |
| CubePlace 固定种子 | 710000–710009，10/10 成功，0 技术失败 | [原始运行](../../.runtime/rehearsals/place_fixed10_v1/manifest.json) |
| 双 RGB 预演 | 710000，1/1，91 个动作、92 帧/视角 | [原始运行](../../.runtime/rehearsals/rgb_place_final/manifest.json) |
| 实际 episode 内暂停恢复 | 第 30 步、0/2 完成时暂停；同路径恢复到 2/2 成功 | [暂停状态](paused_status.json)、[恢复运行](../../.runtime/rehearsals/recovery_final/manifest.json) |
| 恢复保持性 | 暂停前所有轨迹字段前缀不变；两条完成 trace 与不中断对照逐文件 SHA256 相同 | [机器核验](VERIFICATION.json)、[暂停 checkpoint](paused_step30.npz) |
| 主线隔离 | 起始记录的 154 个 src/scripts/configs 文件及当前集合一致 | [起始指纹](mainline_before.json)、[机器核验](VERIFICATION.json) |

这些计数属于开发验收。RGB 和恢复验证重复使用了开发种子，不能相加为独立统计样本。20 个主任务尝试也来自两个任务各十个窄分布 reset，不能据此给出广泛分布上的专家成功率。

自动测试覆盖：二维/非有限动作拒绝、reset 可复现、观察字段无真值泄漏、真实物理抓取、初始在目标/推到目标/单侧接触/被夹着到达/未撤离/未支撑/快速运动/瞬时稳定等假成功负例；报告拒绝伪造 success 与损坏 trace；身份和预算变化拒绝恢复；预算耗尽不加载环境；完成产物重入不改字节；渲染身份不明时拒绝。

## 视觉核查

查看了由实际 MuJoCo RGB 导出的 [接触表](preview/contact_sheet.png)，确认红色立方体与绿色目标可辨识，存在抬离桌面、搬运、松爪、撤离后的落点。上方视角在操作期间会被机械臂遮挡，侧视角补足该过程。初版画面偏暗，已在独立场景增加补光后重新完成 RGB 预演和检查。

![Actual simulation, scripted expert](preview/episode.gif)

GIF 由 [preview provenance](preview/PROVENANCE.json) 绑定到原 trace；没有生成或补画动作。这是专家演示，不是学生策略。

## 开发中保留的负结果

- `place_probe_01`：首个抓取中心导致指尖先接触桌面，240 步停在 descend，未成功。其轨迹保留。
- `place_probe_02`：调整抓取中心后初始高度不可达，IK 残差超过阈值，初始化拒绝；未把它记成策略失败或成功。
- `place_probe_03`：记录器遇到 NumPy bool 序列化错误；修复为明确 Python bool，旧部分运行保留。
- `place_probe_04`：修正坐标/初始高度后两个开发 reset 成功。之后才进行固定种子验收。

所有旧目录保留在模块 `.runtime/rehearsals`。更早探针处于记录器建设阶段，未全部具有最终源码归档/错误摘要；它们不进入上表的最终验收计数。没有删除失败、换掉固定验收种子或修改正式研究阈值。

最终 PowerShell 入口补充了不改变调用方 CWD 的行为。该入口通过最终测试和持久化恢复运行；Lift/Place 固定种子与 RGB 运行的环境、专家、成功判据源文件未因此变化，保留各自原始身份，没有重写历史 manifest。

## 已完成与未覆盖

**完成：** 第一批隔离环境、关节控制、仿真专家、开发记录、双 RGB 预演、成功负例、正常 STOP 恢复和证据审计。主线文件指纹相同，未写主线 STOP/锁，未读写 doastra，未修改只读 lerobot 环境或资产。

**未完成：** 大范围位置/旋转下的专家资格、正式示范数据集、数据 split/归一化审计、ACT/Diffusion 学生训练、空间泛化对照、StackTwo、实机、原主线集成。不能将 10/10 专家开发成功写成“模型已经学会”或“科研假设被支持”。

首版参数为 24 mm/20 g 方块、固定初始朝向、物体和目标各 ±8 mm 初始扰动。三维动作工作空间范围是实现防护，并非全域可达性证书。强杀、断电、临时提交恢复尚未验收；当前只声称正常 STOP 的步级恢复，发现陈旧锁/临时提交时拒绝自动覆盖。

## 复核与下一步

从主项目根目录：

```powershell
.\extensions\manipulation_lab\scripts\run.ps1 test
& .\extensions\manipulation_lab\.venv\Scripts\python.exe -B .\extensions\manipulation_lab\scripts\verify_delivery.py
```

第二条只读取指定的四个开发运行、暂停快照及主线指纹，不启动仿真。后续主项目自然发展会使指纹差异列表非空；那不是对本次隔离事实的追溯否定，应按保存的日期和原始快照解释。

下一批开发目标是：完整专家数据质量与空间分布审计 → 无泄漏数据切分和视觉训练适配 → ACT 小样本闭环学习校准。正式采集、训练和大矩阵仍遵守项目已有预算与明确启动授权，不因这份开发验收自动开始。
