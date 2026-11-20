# IEEE Robotics and Automation Letters (RA-L) 投稿指南与材料准备清单

---

## 一、 IEEE RA-L 期刊级别与学术定位

### 1. 它是顶会还是期刊？级别如何？
* **性质**：**IEEE RA-L 是国际顶级的机器人领域旗舰 SCI 期刊（Letters 快速发表期刊）**，不是普通会议。
* **学术分区与影响力**：
  * **JCR 分区**：**Q1**（Robotics 领域前列，影响因子常年稳定在 4.5 – 5.2 左右）。
  * **中科院分区**：**工程技术 2 区 / 机器人领域 TOP 期刊**，国内绝大多数高校、科研院所均认定为 CCF / CAA 推荐高水平期刊或高水平毕业/评职成果。
* **最重要的专属“双投/直通”机制（RA-L with ICRA/IROS Option）**：
  * 每年在特定窗口期投稿 RA-L 时，系统会让你勾选：*“是否同时申请在顶级会议（ICRA 或 IROS）口头汇报？”*。
  * **如果勾选并录用：你将同时获得一篇 IEEE RA-L 顶级 SCI 期刊论文 + 一次 IEEE ICRA/IROS 国际顶级会议的现场口头/海报报告展示机会！** 这是机器人学术界性价比极高的王牌通道。
* **审稿周期**：以“快速、严谨”著称，通常 2~3 个月给出初审决定（First Decision），总流程约 6 个月见刊。

---

## 二、 稿件包文件清单（已生成就绪）

本投稿工作包已保存在当前项目目录下：  
`C:\Users\28389\Desktop\doastraforgpt\papers\20261008_task_representation\submission_ral\`

| 文件名 | 格式 / 内容 | 用途 |
|---|---|---|
| **[`manuscript_en_ral.md`](manuscript_en_ral.md)** | 优化后的英文学术手稿（IEEE 规范标准分节） | 实际用于排版投稿的正式英文稿件 |
| **[`manuscript_zh_ral.md`](manuscript_zh_ral.md)** | 专业中文对照手稿 | 供作者团队审阅、向导师汇报及交流使用 |
| **`figure_1.png / .pdf`** | 图 1：FTE 架构与 U-Net 剥离示意图 | 矢量 PDF / 高清 PNG，适合双栏排版 |
| **`figure_2.png / .pdf`** | 图 2：100 个未知初态上的成功率对比图 | 矢量 PDF / 高清 PNG |
| **`figure_3.png / .pdf`** | 图 3：毫秒级部署延迟与模型规模气泡图 | 矢量 PDF / 高清 PNG |
| **`figure_4.png / .pdf`** | 图 4：历史纠偏与多阶段拟合负结果图 | 矢量 PDF / 高清 PNG |

---

## 三、 投稿格式规范与排版建议（RA-L 专属）

### 1. 页数与篇幅限制
* **标准页数**：**6 页**（包含所有正文、图表、参考文献；超过 6 页每页需支付超页费，上限通常为 8 页）。
* **篇幅评估**：
  * 当前手稿正文约为 3,800 英文单词，配 4 张图、3 张表。
  * 套入 IEEE 标准双栏模板（`IEEEtran.cls`）后，篇幅恰好完美落在 **6 ~ 7 页**的标准区间内，非常饱满且紧凑。

### 2. 投稿前需要填补的人类作者信息（填空题）
在实际提交至投稿系统前，只需将手稿中的占位符替换为真实信息：
1. **作者姓名与排序**：`[Author 1]`, `[Author 2]` 等；
2. **单位机构**：`Department of ..., University of ..., City, Country`；
3. **通讯作者邮箱**：`corresponding@institution.edu`；
4. **基金支持（可选）**：如国家自然科学基金、校级重点研发计划等（若无则删除 Funding 致谢）。

---

## 四、 投稿系统入口与推荐流程

1. **模板下载**：
   * IEEE 官方模板：[IEEE Article Templates](https://template-selector.ieee.org/) 选择 *Transactions, Journals and Letters* $\to$ *IEEE Robotics and Automation Letters*。
   * 或者直接在 Overleaf 上搜索 `IEEEtran template`，新建双栏项目。
2. **投稿入口（PaperCept 系统）**：
   * IEEE RAS 官方审稿平台：[https://ras.papercept.net/](https://ras.papercept.net/)
   * 注册并登录后，选择 `Submit a contribution to RA-L`。
   * 如果时机合适（每年 7-9 月投 ICRA 选项，或 1-3 月投 IROS 选项），可在提交时勾选会议直通选项。
