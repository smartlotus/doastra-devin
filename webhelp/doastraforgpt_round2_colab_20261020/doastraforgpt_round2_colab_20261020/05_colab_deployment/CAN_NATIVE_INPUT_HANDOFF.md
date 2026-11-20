# Can 原生资格与数据接口交接

状态：用户已明确授权，已发送给原“支线03”对话 `01a15680-b37d-7193-9190-f5410765f9a7`，由原Can执行者按本线计划接续新范围RGB／动作时序资格。此文不授予控制其他会话/机器或重开旧R1的权限。

## 已完成的部署侧工作

根目录：`C:/Users/28389/Desktop/doastraforgpt/webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/`。

- `can_unit/contract.py`：固定原PH身份、官方180/20、确定性45⊂180及共享base45 fit_ids。
- `can_unit/prepare.py`：不依赖h5py的源文件哈希和h5dump官方mask核验；不调用MuJoCo或模型。
- `can_unit/dataset.py`：合法RGB/本体/7D动作NPY mmap、终帧排除、窗口padding和显式归一化；资格回执、文件哈希和base45统计绑定。
- `can_r2_preparation_v1/DATA_CONTRACT.json`：当前准备合同，SHA身份 `48f602845b0a45b6c4a8135fa12baf7ecc76a2119de142cac0d42c03a72c8992`。
- `can_r2_preparation_v1/VERIFICATION.json`：12项本机测试通过；数据数组测试是合成fixture，不是Can原生资格。

原数据64932974字节、SHA `86961df85af1b9c6b9d4182a3755a8a4db6d0660cd550e45cca1f7accdb6d73d` 已重新核验；官方180train/20valid从原文件直接读回，与旧元数据一致。全文件23207动作、train20883/valid2324；固定候选45包含5197动作行。完整HF revision与卡格式版本分开记录。没有改变原文件、旧mask或旧R1终态。

固定salt `doastra-can-round2-base45-v1`，按 `sha256(salt+NUL+source_episode_id)` 升序选前45；同一顺序给出180。它是正式学生结果出现前的部署候选选择，原owner应核对并在自己的正式C2/C3合同中冻结或明确另立版本，不能看到成绩后换名单。

## 必须由原生资格提供的事实

沿用本线第二轮计划C0/C1的新范围，旧R1 CLOSED/UNKNOWN保持不变。当前接口不能生成以下事实，当前准备合同相应字段仍为null：

1. 新平台的可审计启动/结束、实际编译、reset/render/control计数与有限预算；源环境/XML/assets版本身份。
2. 实际相机列表、RGB方向/尺寸、帧索引，不能假定第二相机存在。`observations.image_shape` 是原始HWC RGB形状。
3. 部署可得本体变量及提取代码身份；不能直接提供71D simulator state或物体Truth。
4. `obs_t_before_action_t` 与是否含terminal observation；terminal帧不成为动作anchor。
5. 7D动作分量顺序、world/reference frame、delta/absolute、缩放/单位、gripper sign及20Hz物理时序的实际资格。元数据声明不能替代执行验证。
6. 原始episode/reset-state/父来源的split独立性审计；官方mask不重叠只说明ID分离。

对应机器字段见 `contract.check(..., admitted=True)`。`qualification` 应引用实际回执路径与SHA、原raw SHA、platform/environment、q/camera/action/state-action alignment和initial-state split审计身份。加载器核对回执字节和字段，但不重新证明这些科学/原生事实。

## 派生数组接口

每条原episode保留原source ID/raw SHA和官方partition。`files`只接受：

```text
proprio             float array [N (+terminal), qualified_proprio_dim]
action              float array [N, 7], original normalized [-1,1], no silent clipping
rgb/<actual_camera> uint8 array [N (+terminal), H, W, 3]
```

每文件必须带相对`path`、`bytes`、`sha256`；执行不使用原Windows路径。不导出原state/接触/phase作为额外模型特征。别把多窗口、多相机或重渲染当新增独立示范。

`normalization`显式给出proprio/action的NONE或MEAN_STD、图像三通道mean/std、base45 fit_ids、stats SHA、std_floor；MEAN_STD只从base45动作对齐行拟合，两个剂量共享。没有资格前不拟合原71D状态。horizon需明确传参，没有默认继承PushT/B1。

典型接入（仅在来源/原生资格完成后）：

```python
from can_unit.dataset import verify_visual, Dataset
receipt = verify_visual(export_root, admitted_contract)
small = Dataset(export_root, admitted_contract, dose=45, horizon=frozen_horizon)
large = Dataset(export_root, admitted_contract, dose=180, horizon=frozen_horizon)
```

这些命令只读取/规范化数据，不构建模型。当前真实准备合同会被拒绝，这是正确状态，不能改status或补假receipt绕过。

## 训练仍待冻结

C1通过后，在正式学生结果出现前同时冻结45/180三seed的模型/预处理/optimizer/更新/batch/horizon/fixed-final/评测root和预算。部署侧没有选择Can配方，也没有Can训练worker。不能将PushT或CubePlace的配方直接移植后声称Can已准入。

当前不需要为本交接开GPU。之后明确具名VM、唯一owner和有限资源预算，复用已校验Linux环境，按新cloud规范保留每代Drive checkpoint；真实训练/恢复资格与本地合成测试分开。重型GPU/render串行，不能接管主线正在采集的CPU会话。

## 当前其他任务

部署对话的B1原T4已在2026-10-20 14:32:12UTC确认释放；独立base30 ACT训练10000更新、回传与CPU ACT兼容性检查通过，闭环评测交给原B1owner。主线正在另一个CPU会话采集PushT数据。上述结果都不构成Can原生或学生资格。
