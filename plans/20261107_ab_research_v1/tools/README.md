# CPU工具与参考实现说明

全部工具只在调用处运行，无后台任务。Python 3.10+；schema检查另需jsonschema 4.x。不要为工具自动升级既有冻结科研环境。

| 文件 | 已实现能力 | 未实现能力 |
|---|---|---|
| preflight_inventory.py | 对SOURCES.json白名单文本做有界只读散列，拒绝路径逃逸/敏感目录，独占创建local_acceptance结果 | 不加载权重、不验证provider、不保证仓库原子快照 |
| paired_stats.py | Wilson、精确双侧McNemar、planned配对缺失上下界、规划样本量近似 | 不处理多层随机效应，不自动校正家族或判科学成功 |
| check_contract.py | JSON schema、必需字段、限额、时间、STOP和小回执hash检查，草案阻断 | 不授予权限、不执行完整模型hash核验、不启动实验 |
| plan_alignment.py | 不可变计划对象、t-s lane、到达/过期、合法保留/强制替换语义 | 没有学习门控、真实延迟、动作包络或机器人控制 |
| tolerance_objective.py | 有限正/负动作集合的距离和间隔项，空集合拒绝虚构监督 | 没有网络梯度、训练、可行性保证或教师采集 |

check_contract的“DOCUMENT_CHECKS_PASS_NOT_AUTHORIZATION”只是文档检查，不是资源授权。模板默认DRAFT、execution_enabled=false。launch模式预期返回2并列出缺项；structural模式应返回0。

只读清单缺文件时也返回2，并保存带缺项的事实报告；它不重试到文件出现。结果目标必须处于本包local_acceptance中且尚不存在，源文件完全不改。

合成测试在临时目录创建TEST_ONLY资料，不能将这些假回执带进真实合同。运行：python -m unittest discover -s tests -v。输出与测试范围见shared/DELIVERY_VALIDATION.md。
