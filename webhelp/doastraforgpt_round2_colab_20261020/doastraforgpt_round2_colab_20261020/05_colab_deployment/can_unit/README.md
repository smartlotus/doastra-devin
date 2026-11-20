# Can 数据入口：来源准备与视觉数据接口

当前实际状态：原PH文件64932974字节已重新校验SHA，h5dump直接读取两份官方mask，180train/20valid与历史元数据完全一致。以固定salt和原sourceID哈希排序选45⊂180候选，45条5197动作行；fit_ids固定为这45条。没有新增原始示范、重分验证集或接触未来holdout。

实际文件：`../can_r2_preparation_v1/DATA_CONTRACT.json`、`PREPARATION_RESULT.json`、`CURRENT_MASKS_H5DUMP.txt`。
源revision字段明确为完整SHA，card_schema_revision另列。动作/形状数量复用既有源端回执并校验一致性；本轮没有把重哈希/mask读取冒充全数组有限值、RGB或原生资格。

默认Python的h5py和NumPy ABI不匹配，本轮未改全局/原LeRobot环境，直接复用既有h5dump完成本次只读准备。数据读取代码使用可移植NPY mmap，不依赖h5py；尚不做raw状态到RGB/本体重建。

`dataset.py` 提供未来**经过C1原生资格的数据**入口：合法RGB、部署可得本体状态、7D动作；只接受显式相机/形状/q提取/20Hz动作语义、obs_t-before-action_t、source-bound资格回执和初态split审计。拒绝71D仿真state、未知特征、validation统计、终帧动作anchor、非有限动作和未资格数据。

统计模式必须明确NONE或MEAN_STD，不能继承PushT/B1默认；MEAN_STD只可用base45 action-aligned行并跨剂量共享。图像均值/方差、horizon也须明确冻结。未选择ACT架构、batch或更新数，不填主线配方冒充Can决策。

本模块可验证文件/回执绑定及数据张量，不证明源端physics/render/action对齐；原生结论由Can原owner的真实资格承担。当前准备合同的qualification/observations/action_semantics/normalization/training_recipe仍为null，视觉合格轨迹0，**直接构造Dataset会拒绝**。合成数组单测不能改变这个事实。

下一步：Can原owner在新有限平台合同内完成RGB、本体和动作时序资格，提供合法派生数组和收据后接入此接口；原R1 CLOSED/UNKNOWN仍不可重开。没有Can训练worker或训练发车、没有云VM租用，公开asset再分发权限仍UNKNOWN，本轮没有上传原始文件。

## 合格数组的本地便携导出

`export.py`只在完整合法数组/真实资格回执通过后创建新归档，按声明文件白名单复制；不带原HDF5、71D状态、目录内其他文件或凭据。不在这里做云上传或资产再分发。当前未资格的真实准备合同会在写输出前拒绝。

```text
python -B -m can_unit.export build --source <合格数组根> --contract <实际资格数据合同.json> --output <新的导出目录>
```

输出 `.tar.xz`、外层资产manifest与COMMITTED回执；归档不等于训练资格。使用通用安全stage校验压缩包哈希并解包，随后从归档根运行：

```text
python -B -m can_unit.export verify --root .
```

这会验证全部资产、实际执行代码、来源合同、资格回执和共享base45统计，并保持180train/20valid/45subset及各原episode归属。原生资格结论仍由源端证据承担；不会因文件哈希通过就构建模型。
