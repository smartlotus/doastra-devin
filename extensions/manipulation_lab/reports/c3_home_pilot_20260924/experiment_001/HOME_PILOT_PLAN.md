# C3 x 位移覆盖开发试点：手动发车规范

状态：**代码、冻结配置、短预演与操作台已准备；本试点未启动**。只在用户手动双击 `Start_C3_Home_Pilot.bat` 后启动，绝不因离线诊断完成自动发车。试点是 `development_only`，不继承 C1/C2 实验 run，也不进入空间条件。

## 唯一干预与固定阶段

现有 ACT/RGB/本体状态、动作定义、优化器与 home 任务成功判据不变；使用新的、独立的专家示范队列。`c3_x_offset_v1` 在 reset 时保持原物体和目标 y 抽样，将目标 x 设为 `object_x ± 0.030 m`，按 seed 奇偶固定正负号；所有新初始几何仍须过环境约束和专家成功核验。该试点测试是否能产生足够 dx 标签，以及学生在这种数据下是否出现 dx 和 home 信号。它不能与旧数据队列作纯单因素因果估计。

手动 BAT 顺序启动现有安全协调器的 **core 六阶段**：

1. 支线资源门通过后，渲染采集 seed 875120–875139 的 20 次固定尝试，活跃时间上限 600 秒；保留失败，不补采到门通过。
2. 只从这一个新 source 建立独立 RGB bundle，保留 train/validation/test 切分与全部来源尝试；数据准备在支线 STOP 下可暂停并从原目录恢复。
3. 训练前执行写一次的 `C3_COVERAGE_GATE.json`：成功示范 ≥16；train dx 运动帧比例 ≥6%；正、负运动帧各 ≥8。失败时不发车训练；不修改阈值或换名重试。
4. 单个新优化 seed 875201、uniform sampler seed 875202、ACT 1000 更新/600 活跃秒；从新随机初始化开始，预算 v2、每 100 更新 checkpoint。此为有界开发试点，不满足 C3 重复优化种子的确认要求。
5. 对相同的新开发 home seed 875300–875303，分别运行训练前基线与最终模型；每臂最多 600 秒，按原 240 步、原成功判据保存轨迹。seed 未用于示范，也不同于旧 840000–840019。随后生成配对报告；不启动预留的 spatial run。

评估完成后 `c3-report` 从已提交的轨迹输出抓取接触、抬升、物体到目标、支撑、释放、撤离、稳定成功的分母和逐 seed 记录；另对新 train/validation 运行教师帧诊断，报告固定的 dx 开发信号。若阶段未完成，返回 WAITING，不能生成“成功”报告。

## 控制与恢复

入口：[Start_C3_Home_Pilot.bat](../../../Start_C3_Home_Pilot.bat)。首次打开会验证冻结输入与支线资源门，然后只发车一次。随后显示轻量 TUI：`P` 请求安全暂停，`R` 仅在进程退出、同一运行身份与剩余预算有效时恢复，`Q` 只关闭窗口而不停止后台工作。再次双击 BAT 不建立第二份 operation；打开已选 operation 的监控。TUI不提供空间阶段发车键。

协调器已有单一 `active.lock`、`worker.lock`、各 run 身份/源码/数据 hash、原子提交和存档。采集在控制步边界保存 MuJoCo 状态及专家状态；训练在 update/checkpoint 边界保存模型、optimizer、随机数和采样轨迹；评估在 episode 边界停止，预算中断保留 partial 轨迹。`P` 是请求而非立即强杀，须等待当前安全边界；无法完成且预算已耗尽时保留现场，不改 cap。GPU/渲染阶段串行，资源门只用 `manipulation_lab` 作用域，不读取或控制 N9。

固定输入、seed、run 路径、阈值和源码哈希由 `configs/c3_home_freeze_20260924_001.json` 绑定。每个已用 run 都拒绝覆盖；代码或输入改变则需另拟新的身份，不能修改旧 hash 来续跑。模型权重仍在 `.runtime`，小型证据可另行归档到 Git。

本试点若仅表现为验证 loss 降低、dx 教师帧有信号或 1/4 home 成功，都不足以单独确认完整 C3。后续多优化种子、实用 home 成功门和独立确认仍是单独的研究决策。

## 发车前工程证据

[ENGINEERING_SMOKE.json](ENGINEERING_SMOKE.json)：两条独立正负位移渲染轨迹成功，带 RGB；第 30 控制步暂停并恢复后的两条无渲染轨迹与不中断参考逐字节同 SHA。[DATASET_GATE_SMOKE.json](DATASET_GATE_SMOKE.json)：另 8 条队列外渲染轨迹均成功，生成独立 6/1/1 切分；train dx 运动帧占比 7.14%，正/负 26/12，简化的同一覆盖门实现通过。它们只是代码与来源门验证；没有使用 20 条正式试点 seed，也没有启动模型训练或 home 学生 reset。`c3-pilot --once` 已只读显示六阶段 WAITING；`c3-report` 在无运行时返回 WAITING。
