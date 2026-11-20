# 后续新训练包：保留每代云端 checkpoint

适用：本目录最新源码生成的新包。原已冻结/运行/完成的包保持原字节、合同与资格，不热改。

## 变更

当前 `portable_unit/train_worker.py`、`cubeplace_unit/worker.py` 不再调用历史 `checkpoint_store.prune`。每个已COMMITTED的完整checkpoint留在目标目录；仅删除本attempt已完成目的端读回校验的本地暂存对象。历史prune函数仍保留给旧合同的明确使用，不是当前worker自动路径。

新包必须冻结三个正整数字段：

```text
budget.min_free_bytes
budget.checkpoint_reserve_bytes
budget.max_output_bytes
```

每次创建checkpoint前，检查本run已有输出加一代预留是否超过总输出帽、本地临时盘是否有最低余量加一代预留；生成胶囊后再次检查实际大小不超过预留。拒绝时保留先前完整提交和可用本地对象；不会靠自动删除云代来满足预算。拒绝并不代表安全暂停成功，必须按实际STATUS/错误和最后有效COMMITTED报告未提交更新区间。

六模型/大量世代的空间预算应依据实际完整胶囊大小、保存频率和全部代数计算，不能沿用“两代”估计。字段缺失或空间不足会拒绝保存，未取得足够预算前不启动新训练。同步是逐代阻塞提交，目的端读回完成后才继续；当前尚未实现可独立验收的网络挂载硬超时/异常安全暂停或VM自释放supervisor，不能声称已通过这些能力。

回执新增 `verification_level=DESTINATION_FILESYSTEM_SIZE_AND_SHA256_READBACK`；这说明同一文件系统视图的大小/哈希核验，不是Drive服务端API或跨VM恢复。新规范要求的独立持久性/跨VM实测仍是明确未覆盖项。

## 验证范围

- 4个连续COMMITTED对象均保留；耗尽输出预算时拒绝新存档，所有旧对象字节不变。
- 缺失/矛盾存储预算拒绝；新worker保存路径不再调用历史prune。
- 当前portable/B1相关39项工程检查通过，包括两实际子进程的合成CPU模型恢复；另3项保留/容量检查通过。总42项当前工程证据，不是新源码包ACT/GPU资格。
- 第一轮容量测试错误地将Path而非生产入口使用的字符串作为parent，已修正测试输入后通过；运行源码未为此放宽JSON规范。

新tools归档和SHA以 `DELIVERY_BUILD.json` 为准；旧tools/env/B1 v2归档保留。新源码指纹不同，后续资格/正式输入需绑定同一新包，不修改旧manifest或补旧hash通关。

## 接续方式

当前主线CPU数据采集无需任何改变。主线/支线owner在准备**新的训练输入与空间预算**时读取本文件并选择其冻结源码快照。B1旧v2资格和独立base30训练仍只对应原快照；不替换包内文件，不重新运行旧封口资格。
