# 项目映射与交接

所有下列路径相对项目根 `C:/Users/28389/Desktop/doastraforgpt`。索引用于定位，不证明最新运行状态；先看代码及明确run原始证据。

| 需要了解 | 入口 |
|---|---|
| 权限和读取范围 | `AGENTS.md`、`docs/AGENT_WORKFLOW.md` |
| 科研路线 | `docs/RESEARCH_TRACKS.md`、`plans/RESEARCH_TRACKS.json` |
| OpsPipeline适配 | `docs/OPS_PIPELINE_PROFILE.md`；宿主可用时读取 `C:/Users/28389/.agents/skills/pipeline-ops/SKILL.md`，不修改全局skill |
| 通用执行与控制 | `scripts/run.ps1`、`src/spatial/runtime.py`、`workflow.py`、`control.py`、`control_worker.py`、`tui.py`（后五项均在 `src/spatial/`） |
| 通用TUI | `docs/TUI.md`、`Open_Monitor.bat` |
| N9专用操作 | `docs/N9_RUNTIME_DESIGN.md`、`docs/N9_OPERATOR_GUIDE.md`、`operations/n9/entry.ps1`、`scripts/n9_operations.py`、`scripts/n9_monitor.py` |
| N9用户入口 | `发车N9.bat`、`暂停N9.bat`、`恢复N9.bat`、`监控N9.bat`、`查看N9状态.bat`；见 [当前约定](n9-operations.md) |
| N9恢复优化证据 | `scripts/n9_resume_support.py`、`tests/test_n9_resume_repairs.py`、`reports/n9_resume_repair_20260926/REPAIR_REPORT.md` |
| CubePlace独立任务 | `extensions/manipulation_lab/Manual_Launch.bat`、`Open_Monitor.bat`（同目录）、`scripts/run.ps1`（同目录）、`src/manipulation_lab/`（同目录） |
| 运行事实 | 明确run的manifest、原始记录、checkpoint、gate和控制日志；不要用历史READINESS替代 |

## 已知经验如何使用

- N9的2026-09-26修复已改为实际GPU占用检查，不再用CPU Python命令行关键词判断冲突。其他控制器可能仍有旧逻辑，排查需核对实际调用路径，不能把N9修复泛化为全项目已修复。
- N9 TUI只读，Q仅关闭观察窗口；人工暂停只走暂停BAT，在安全工作边界生效。`docs/TUI.md`中的旧通用F/E/P/R操作不能套用到N9。更改文档不等于其他阶段已迁移为只读TUI。
- 旧操作文档可能记录当时的未完成状态。当前进程与新run可能已前进，不能仅凭旧文档认定任务尚未发车或继续重复启动。
- 项目运行身份可能绑定源文件集合或提交；修改、提交、切换分支前确认实际覆盖范围，不能靠改指纹解决漂移。

## 最小有效交接

沿用对应任务的既有报告或交接文档，不为每次对话制造新体系。只记录足以接手的信息：

```text
目标与范围：当前用户要完成什么；哪些研究/运行已获授权。
研究周期：哪个失败解释改变、学生学会哪段行为、下一笔预算为何值得投；证据和未决问题。工程任务按实际范围记录。
改动：涉及的文件、行为变化及必要设计取舍。
代码身份：分支、commit、尚未提交差异；远端同步结果。
运行身份：明确run路径、配置/输入指纹、所有者信息的采样时间。
当前事实：运行中/暂停请求中/已暂停/完成；证据路径与采样时间。
验证：实际执行的命令、结果、证据路径及未覆盖项。
用户操作：启动、监控、暂停、恢复入口；精确参数和前提。
下一步：可直接执行的下一项；阻塞条件和解除办法。
```

写入前根据当前证据更新，避免把过期PID或旧结论当成实时状态。机器状态由原所有者写，交接只是索引。下一位Agent先核对活动进程与run，不从头重跑已验收工作。

研究交接按 [科研优先准则](science-first.md) 先传递问题、行为证据与下一步决策，再列工程状态。宿主插件暂不支持新参考的读取选择器时，直接按磁盘路径读取；不为完成读取增建门禁或改全局插件。

## 在其他模型中使用

本skill保存在项目的 `.agents/skills/doastra-research/`，目录整体可移交。支持仓库skill发现的宿主可在重新加载后使用 `$doastra-research`；不支持的宿主直接读取本目录 `SKILL.md`，再按需读取引用文件即可。是否自动发现取决于宿主，不能仅因目录存在就声称已注册。

根 `AGENTS.md` 顶部提供强制读取入口，每个新对话、接手Agent及获授权子Agent都需先读完整正文和任务相关参考，不能只靠自动发现。交接注明读过的文件与适用要求；接手方仍须自行读取当前版本。

其他宿主若不加载AGENTS.md，应在其项目启动指令中明确提供“先读根AGENTS.md及 `.agents/skills/doastra-research/SKILL.md` 再工作”。这是Agent指令约束，不是操作系统或工具调用拦截器；不能声称可以强制一个忽略项目指令的宿主。本skill没有常驻服务，自动上传等行为由接手Agent在相应开发交付时执行。
