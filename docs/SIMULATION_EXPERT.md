# 仿真专家与数据接口

## 代码
expert.py：ExpertWorld、推动接触候选、ShootingExpert、质量门。
expert_data.py：采集、重放、清单、完整性检查、ExpertDataset、训练集统计。
expert_cli.py：开发探针/回归/独立验证/正式采集/读取检查。
configs/expert_collection.json：冻结采集设计。configs/research.json：v2-expert自动接入。

## 当前命令（从doastraforgpt运行）
    .\scripts\run.ps1 expert-smoke
四条已知开发回归轨迹，不是正式研究成功率。dataset标development，training_ready=False是预期。

    .\scripts\run.ps1 expert-validate
八个额外开发初态，每次60秒，检验更广情况，不能当正式统计。

    .\scripts\run.ps1 expert-probe --seed 41000 --condition home --seconds 120
单条开发探针，仅允许≤240秒。保留全部失败结果。

    .\scripts\run.ps1 expert-collect --confirm COLLECT
正式248次尝试，需要用户发车；本次开发未执行。
可以用--run加明确原run路径恢复；spec、代码、资源hash必须一致。

    .\scripts\run.ps1 expert-verify --run 实际专家run绝对路径
核对所有请求、receipt与数据清单；同时输出已接受轨迹的采样帧图。

    .\scripts\run.ps1 expert-data-check --run 实际开发smoke目录
按ACT和Diffusion时间窗口读取，并计算一次无梯度训练损失。
ACT需临时进入训练分支启用VAE，仅内存操作；无optimizer.step，无权重保存。
有限损失只证明输入合同兼容，不能证明数据能提升训练后成功率。

## 数据
episodes/*.npz：两相机、五关节、动作、诊断状态与qpos重放信息。
receipts/*.json：请求、来源simulation_expert、质量结果、配置、hash、专家计算开销。
dataset.json：仅合格轨迹；all_attempts包含失败，分条件统计不隐藏失败。
train_statistics.json：只使用train部分计算状态与动作统计，不使用验证/测试。
gate.json/terminal.json：工程完整性与训练资源是否足够，分别表达。
数据不是LeRobot v3目录，使用ExpertDataset直接作为PyTorch Dataset，避免伪造格式兼容。

## 可学习输入
ACT：图像[3,224,224]、state[5]、action[16,2]、action_is_pad[16]。
DP：图像[2,3,224,224]、state[2,5]、action[16,2]，前后边界有padding mask。
每个样本取真实观察t与动作t；DP窗口遵守[-1,...,14]动作索引。
不向学生暴露block_xy/target_xy/qpos/专家候选分数。
训练代码仍需使用匹配的normalizer，并做数据划分与训练后任务验证。

## 诚实边界
专家成功证明相应轨迹可行，不证明所有同单元初态可行。
专家失败不证明物理不可达。
四条回归样本与八条开发验证都不能用作论文最终held-out结果。
通过重放和稳定保持，不等于经过实机安全验证。

