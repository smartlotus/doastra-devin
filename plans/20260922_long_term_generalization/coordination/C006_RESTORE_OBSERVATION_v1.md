# C006/v1：零动作原生恢复与真实观测诊断

执行Owner：01a1425a-d16e-7612-a366-4d9ce6d6d060；Planner：01a1429b-873c-7e61-972b-7734d16e0808。
依据：用户已恢复科研及持续有界实验授权；C005真实技术停止；网页c005_failed_entry_diagnostic_20261016_v1/LOCAL_REVIEW.md。本包包含最小诊断实现、必要验证、冻结及一次实际运行，不再逐步询问。C005原run、源码快照、合同/预算和失败事实保持关闭，不热修或resume。

## 唯一问题与固定来源

定位完整native restore后的真实输入不一致发生在哪些通道、是否与当前受测backend复用有关。不是训练、扩大示范或修复有效性试验。

- F：C005已打开失败cut，6102|visit|2306101612，step72；输入指针/原始SHA见reports/multiroot_correction_20261016/FAILED_ENTRY_INPUT_PINS.json。
- P：C005已成功进入专家的6101|visit|2306101608，使用其原保存cut72作为正向参照，不声称恢复了旧专家终点或完整六例运行历史。先核该cut、source query72及receipt身份。
- 只读完整原native cut，不经过END差分。不改旧检查，不使用bank图像替代实时输出。

## 预注册执行顺序与上限

1. 新backend A：恢复F，真实get_observation一次，保存数据和判据。
2. 释放A，新backend B：恢复P，同样一次观测。
3. 仅当P严格匹配且没有其他技术无效，在B不重新初始化条件下恢复F，再一次观测。否则停止第三步，明确未执行。

总上限：2backend初始化、3完整native restores、3get_observation调用/3双相机观测对/6单相机render、300累计活动秒、256MiB新诊断产物（含临时原子写入）。**env.step=0、mj_step/物理substeps=0、reset=0、teacher/student/encoder forward=0、神经模型加载=0、搜索/trial=0、训练=0、新root=0。** 构造物理model/data/renderer允许，但其隐藏调用必须先检查并纳入；不能把隐式物理推进排除计费。初始化另有观测或积分而无法满足以上帽时，先报告，不启动或现场扩帽。

每单元完成其唯一一次真实观测和原子证据保存后为安全边界；STOP到边界保存退出，不强杀。未知未提交观测不自动重试，保留计费与UNKNOWN。不要为测试再重复三次或新增矩阵。正式创建的新诊断run/冻结合同与C005分开；用既有scripts/run.ps1及控制/只读监控/独立worker路径，短任务可能在观察器附加前结束，已终结就读结果，不创建虚假常驻observer。

## 必须保存的证据

- expected和实际get_observation输出的两路RGB与五维joint原数组；canonical转换前后的dtype/shape与SHA，完整两帧输入hash。历史previous帧仍是原包真实previous，但current必须真正重渲染。
- 逐字段精确相等、差异元素/像素数、逐通道max/mean绝对差、首差异位置；差值计算先转换足够宽类型，不能uint8减法溢出。不要只存汇总丢掉actual。
- 恢复前、恢复完成但观测前、观测后的integration、native bytes长度/SHA，body_pos/quat、target、step/horizon、RNG、已确定相关的act_ids、相机/模型视觉参数及wrapper状态；只有源包实际保存过的字段才有历史expected。未保存字段写UNKNOWN，不用默认值伪造历史证据。
- 可在256MiB上限内保存观察前后native bytes以支持核查；复用只读原输入引用，避免无意义复制所有资产。只选相关的小型model/wrapper字段，不能pickle整个renderer或无边界复制模型/网格。
- actual必须在原一致性断言报错之前持久化，再执行原严格字节/hash判据，保存原异常及调用阶段。可以在新诊断范围包装getter拦截存档，但不得改变返回内容/调用次数或修改上游文件。原严格判据的MISMATCH是本诊断有效观测，不是“通过恢复”；异常物理推进、数据缺失、身份失配等技术错误则关闭。

## 必要实施与验证

复用C005冻结native.restore/原canonical转换和指定只读上游环境；C006_ENV_CONTEXT.md已核get_observation源码无step，但执行端仍核完整backend工厂及直接调用者。可在独立诊断模块添加观察拦截/计数/落盘；不修改lerobot或C005运行代码来让比较通过。

在独立CPU夹具验证不一致先落actual再报错、uint8差值安全、调用计数/顺序、零step/forward保护、缺证据拒绝、STOP/完整单元不重放。只测新增路径，不重跑全仓。实际运行前冻结输入/新源码/资源/上述序列及帽，检查GPU/磁盘/owner/STOP；新增工程必须止于这三次观测所需能力。

## 判读与下一步

- F fresh与reused都不匹配，P匹配：提示F入口特异因素；按真实通道/状态差异定位，不直接认定坏数据。
- F仅reused不匹配：支持在此有限顺序下的生命周期/历史依赖，需要具体差异才能修复。
- F/P fresh均不匹配：广泛恢复/观测差异，停止第三单元，不扩root。
- 仅joint或仅RGB不同：据实际来源定位，不能把少量像素差异直接称渲染随机性。
- 全部严格一致：NON_REPRODUCED/UNKNOWN，停止本诊断，不宣称原故障已修复，不自动继续专家。当前仅一个P恢复，不等于旧六例搜索/渲染历史。

本包不包含生产修复、新expert搜索、剩余来源补跑或训练。下一身份需明确原6已完成、1已尝试但0trial/live技术失败、5未进入的来源及旧成本；不可重新命名为独立新队列或绕过双来源门。

## 交付与回报

输出诊断完整报告/原始数组、逐单元判读及资源账；紧凑回执reports/l1_coordination_20261016/C006_RESULT.md，包含DONE/BLOCKED/STOPPED、合同/源码/输入身份、实际次数、逐通道差异、原始指针、明确支持/未决、唯一下一步。已有六合格片段不受影响，不计新增示范。

完成后一次向规划端回传路径/SHA，由规划端判断是否需要针对性修复或保留未知。仅范围/资源无法满足或用户STOP才提前询问；无需逐观测确认。不新增服务/定时任务/模型API，不重复网页诊断。执行端独占代码/.ops/Git，精确备份本包/网页归档/相关上下文及稳定元数据，原始NPZ仍本地保留。
