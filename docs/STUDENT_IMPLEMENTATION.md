# 学生阶段实施合同
2026-09-09。开发和有界真实学生训练由用户本轮授权；完整矩阵等“再度发车”。
旧运行已COMPLETE，原始数据、模型和配置不改。所有新产物在doastraforgpt。

实现：固定专家数据/样本ID → mmap缓存和公共归一化 → ACT真实训练 →
完整checkpoint/恢复 → 明确checkpoint评估 → 补充局部确认 →
三组×三seed同预算训练/独立测试 → 报告。
TUI保留F旧流程，新增B学生阶段；P和R对两类运行都有效。

小训练验证：150真实optimizer updates，microbatch4/accumulate4、fp32，
测试保存/恢复下一更新一致性，再从新checkpoint做短rollout。
其后可按本轮授权进行有界pilot；不启动900集补充确认或9训练run矩阵。
数据来源只用现有expert train，不把validation/test用于归一化或样本选择。
公共统计使用home/target±X20/±Y20这五个单元的train池。
ACT重新初始化策略头，仅视觉主干使用同一ImageNet初始化；不用旧策略权重微调来混淆数据干预。
主要推理A0，A2为次要固定对照；不按最终测试挑模式。

正式矩阵：current_support、random、stratified，每组20条，三组共享校准信息。
train seeds101/202/303，selection seeds901/902/903，5000更新作为第一观察窗口。
不声称5000最优；小试没有任务学习信号时保留结果并停止矩阵，不自动扩预算。
最终13目标条件（home、四方向10/20/30mm）、seed80000起；不能使用测试反馈选择checkpoint。
checkpoint选择用五个训练位置的独立validation示范动作误差。

恢复必须携带模型、optimizer、scheduler、Python/NumPy/Torch/CUDA RNG、独立采样器状态、
实际更新步、elapsed累计和数据身份。STOP在更新边界保存完整检查点。
所有代码在正式长跑前冻结；有错误先停止再修，不热改运行中的训练器。

