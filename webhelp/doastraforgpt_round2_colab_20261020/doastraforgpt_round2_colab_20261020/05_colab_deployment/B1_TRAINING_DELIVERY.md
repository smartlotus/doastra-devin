# Colab 方块放置 ACT：训练与回传交付

## 实际结果

2026-10-20，原 T4 上完成独立 **base30、seed886101、固定10000更新**。读取原始 `TRAINING.jsonl` 验证10000条连续更新，40000个采样窗口，loss/梯度均为有限数。包含checkpoint保存的训练活动时间 **993.350秒**。完整六模型30/120剂量对照尚未执行：扩量90条数据仍缺。

此前，同一输入与平台的两进程完整状态恢复已通过：3次工程更新、42.032秒，model/AdamW/sampler/RNG/stats/recipe与下一次更新指标均一致。资格更新未计入上述10000次训练。

## 已交付文件

- 推理包：`received_inference/b1_linux_base30_seed886101_20261020_v1_export_v2.tar.xz`，45002360字节，SHA256 `6af6ac499b58430393142d6db59d84203295d11189cb5ca80d452343d06a3a7d`。
- 已展开且验收的推理目录：`received_inference/b1_linux_base30_seed886101_final10000/`。
- 原始训练回执、全部10000条训练记录和事件：`observations/b1_trained_20261020T143108/`。
- 数量、哈希与固定终点复核：`observations/B1_TRAINING_RAW_VERIFICATION.json`。
- 本机实际ACT加载/前向结果：推理目录中的 `LOCAL_ACT_VERIFICATION.json`。

本机CPU实际加载最终ACT，模型张量指纹完全一致。两个固定train锚点的预测为 `[2,16,4]`，与云端CPU预测最大绝对差 `1.1920928955078125e-6`，通过事前固定的 `rtol=1.3e-6 / atol=1e-5`。本机使用已存在的只读LeRobot环境，无安装或源码改动，未调用GPU、optimizer、物理或渲染。

导出第一次因OrderedDict/dict容器类型被严格指纹误拒；最终完整checkpoint可正常读取。已保留失败目录，v2按原mapping类型核对张量；回归同时验证改变张量会失败。未重训、改seed、选择checkpoint或放宽推理容差。

## Drive完整恢复点

根目录：`MyDrive/doastra_round2/b1_training/b1_linux_base30_seed886101_20261020_v1/`。

最终回执：`checkpoints/g_010000_865c580373b747abb610ff0454fbc69a.COMMITTED.json`。
最终完整对象147476913字节，SHA256 `2964f2dc0ed3b7eb7c2febde8b004a5ae143834786606f356c344f964b8825a5`。
恢复胶囊包含模型、AdamW、采样序列/游标、Python/NumPy/Torch/CUDA随机状态、统计、配方、步数和累计时间；未把完整优化器下载本机。

本次沿用冻结前的保留策略：step0、2500、5000及最后两代，实际保留5个完整对象（两代step10000），37个被退役对象的回执仍在。新云skill的“每代都保留”不追溯宣称已用于本次旧冻结run。后续新工作包采用新规范。

已核验层级是**同一Drive挂载读回**。未做Drive服务端API独立读取或“删除VM后再新建VM恢复训练”的实测，因此不声称完整训练状态已通过跨VM恢复；单独环境包此前已在另一CPU VM独立恢复通过。

## 费用与机器

T4会话名 `doastra-r2-b1-cubeplace-t4-20261020`，endpoint `gpu-t4-s-kkb-ass1a1-33vskq9dz5vln`。
最终产物已持久保存并取回后，于 **2026-10-20 14:32:12 UTC** 在服务端分配清单确认释放，见 `observations/CLI_T4_RELEASE.json`。没有停止另一个CPU会话。

账户历史快照197.92CU、合计1.15CU/h不能单独归因于此T4或本次训练，**本次精确CU费用UNKNOWN**。10000步训练耗时不是整个VM租用/部署/上传/故障/导出总时长；原始过程记录保留，未将它们计作零。

## 科学边界与下一步

loss前1000更新均值0.79143、后1000均值0.09450，仅说明这次优化指标变化。没有实际闭环评测，**学生抓取/运输/放置是否学会仍未测量**；不能报告成功率或方法有效。

下一项是B1原任务owner使用这个固定最终模型准备本地推理接线和有界闭环评测；保持双RGB128/6q+reset-known-goal2+strict-past accepted-command-memory3，4D动作、H16/H4、train-only统计和原CubePlace成功谓词。先冻结评测范围、平台/原生资格与独立roots，再通过原入口执行，不重开旧失败或UNKNOWN。不能把这个独立seed的模型充作完整30/120多seed比较。

本部署任务仍有主线24/96数据与自身资格、CubePlace新90示范/正式配对合同，以及Can专用后端和原生视觉/动作配方等未完成项。
