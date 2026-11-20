# 科研开发规范插件与 Astra 执行模式

本文件记录 doastraforgpt 专属科研规范插件是什么、装在哪里、怎么用、验证到什么程度，以及 **Astra 执行模式**的定位与行为。插件的完整使用说明（工具参数、检查项定义、门禁细节、测试命令）在同目录 README：`.dsh/plugin/doastra-research/README.md`。

## 结论摘要

- 科研规范本身没有第二份：**唯一权威文本仍是 `.agents/skills/doastra-research/`**（`SKILL.md` + 5 个 `references/`）。插件只读取它，不复制、不改写、不迁移，根 `AGENTS.md` 的强制读取路径不变。
- 插件提供两件事：只读工具 `doastra_research`（权威读取 + 交付自查），以及 **Astra 执行模式 preset**（按规范工作的执行Agent组合，带策略与两道窄门禁）。
- 两者都已装入 desktop profile；`doastra_research` 在本会话工具列表可直接调用，`preset-astra` 已注册进组合。
- Astra 的门禁只作用于该模式创建的会话，且只拦"项目内写入"和"`git commit`"两类动作；不拦 shell 执行，不参与授权判断。

## 为什么做这个

根 `AGENTS.md` 要求每个新对话、接手Agent和获授权子Agent在实质工作前完整读取 `.agents/skills/doastra-research/SKILL.md`。这条要求靠指令文本传递，于是有三处不够硬：

1. **读取时机与完整性不可核对**：子Agent可能读得太晚、只读一部分，或用旧会话摘要代替正文。
2. **读的是不是当前版本没有凭据**：文件名相同，内容可能已被改动。
3. **可判定的准则只能人工复核**：交付里声明的文件是否真的存在、声明的 commit 是否等于本地 HEAD、N9 监控按键是否仍只产生退出信号——这些是能用代码判定的，不必每次靠人读。

`doastra_research` 对应解决这三点：正文按需逐字返回并附 SHA-256 指纹；检查项给出可复现的判定和证据。

Astra 模式进一步把"按规范做"变成执行面的默认状态：策略常驻、动手前必须先读正文、提交前必须先自检。它不是新的研究流程，而是把已有规范落到一个可选择的执行Agent上。

## Astra 执行模式

### 定位

**执行Agent模式，不是规划模式。** 选它之后，模式默认把已授权的工作做完；规划只在任务本身需要设计取舍时做，不是常驻协作状态（所以组合里不挂 `plan-mode` 行）。这条来自用户对本次需求的明确表述。

### 组成

`presets/astra.patch.yml` 插入一条 `@deepseek-ai/dsh-agent-preset` 声明（`id: astra`，显示名"Astra 执行模式"），组合出：

- 身份：`dsh-persona`（执行Agent定位 + 工作目录）
- 指令：`dsh-agent-instructions`
- 读写与搜索：`tool-pwsh`/`tool-bash`（按平台二选一）、`tool-fs`、`tool-fs-search`、`tool-jobs`
- 规范入口：`skill-filesystem` + `tool-skill`（项目内其他skill仍可发现）
- 项目专属：`doastra-research-plugin`（权威读取与自查网关）+ `astra-mode`（策略与门禁）
- 上下文管理：`compaction-basic`、`command-compact`、`tool-result-pruner`（阈值 24000 字符，高于 standard 的 8192，避免正文与检查结果被裁剪）
- 委派：`tool-subagent*`、`workflow-ptc`、`tool-workflow`
- 交互：`tool-ask-user`、`tool-todo`、`tool-goal`、`tool-web`、`tool-present`

与 standard 的差别是**有意**的：不挂 plan-mode；把项目规范放进执行面并用门禁兜住；提高工具结果裁剪阈值。

### 策略

`astra-mode` 在 preset 作用域内注册 prompt section `astra:policy`（order 400，位于 plan 策略之前），正文在 `lib/policy.js`。它规定：

- 动手前先 `doastra_research(topic="read")` 取全文，再按任务读相关 references；
- 执行纪律：只改本项目、不用 git 提交绕过失败、正式运行期间不热改运行代码、按任务身份处理进程、资源冲突排队而不杀进程；
- 证据纪律：分开报告六类结论、对照原始证据、保留负结果、不把计划写成已实现；
- 交付前必须跑 `check` 并处理 fail 项；
- 委派给子Agent时必须自带读取要求、验收标准与证据路径（子Agent没有本模式工具）。

### 两道窄门禁

| 门禁 | 触发 | 条件 | 后果 |
|---|---|---|---|
| 读取门禁 | `write`/`edit`/`str_replace_editor` 目标路径在项目根内 | 本会话尚未通过网关取得 `SKILL.md` 全文 | 拒绝该次调用并给出补读指引 |
| 提交门禁 | shell 工具里的 `git commit` | 本会话尚未跑 `check`，或 `check` 有 fail | 拒绝并给出原因与失败项 |

设计上刻意避免门禁自己制造事故：

- **只拦能证明的**：路径解析不出、目标在项目外、无法确定会话工作区时一律放行；
- **证据来自冻结结果**：由 `tools/result` 观察成功结果记录，失败或只读片段不算读过；
- **按会话隔离**：证据绑定 `agent.id`；
- **可关闭**：`ASTRA_GATE=off` 在部署层关闭（有意的部署开关，不是Agent可自行绕过的路径）。

## 装在哪里

| 项目 | 值 |
|---|---|
| 插件源码 | `C:\Users\28389\Desktop\doastraforgpt\.dsh\plugin\doastra-research\` |
| profile 依赖 | `C:\Users\28389\.dsh\profiles\desktop\package.json` 中 `"doastra-research-plugin": "link:...doastra-research"` |
| bundle 选择 | 同文件 `dsh.profile.bundles` 末尾的 `doastra-research-plugin` |
| bundle 补丁 | `./cordis.patch.yml`（网关行）+ `./presets/astra.patch.yml`（Astra preset 声明） |
| 组合行 | `include:doastra-research`、`include:preset-astra`（均 `status: schema`） |
| 工具名 / preset id | `doastra_research` / `astra` |

安装方式是 pnpm `link:`：profile 的 `node_modules` 指向项目内这个目录，改实现不需要重装。但宿主会缓存已加载的 ES 模块，改 `lib/` 后需要重启应用；仅新增/修改 patch 文件与 preset 声明已实测可热加载（见下）。

## 1.1.x 故障与修复：模式选择器看不到 Astra

**现象**：`include:preset-astra` 已在组合里（`status: schema`），但模式选择器没有"Astra 执行模式"，重启应用也没用；设置页 preset 卡片显示 `加载失败`。

**根因**：preset **子行**的 specifier 交给 Cordis loader 的 `Entry.import()`，它只对以 `.` 开头的 specifier 做路径解析：

```js
name.startsWith('.') ? import(new URL(name, ctx.baseUrl)) : import(name)
```

而 preset 上下文的 `baseUrl` 是声明行插件自身（`@deepseek-ai/dsh-agent-preset`）在**应用档案内**的位置：

```text
.../resources/app.asar/dsh/node_modules/@deepseek-ai/dsh-agent-preset/
```

因此两种写法都会让该行导入失败：

| 写法 | 失败方式 |
|---|---|
| `../astra-mode/lib/index.js` | 按 baseUrl 解析进 `app.asar`，模块不存在 |
| `C:/.../astra-mode/lib/index.js` | 走裸 `import()`，Node 把 `c:` 当未知 URL scheme（`ERR_UNSUPPORTED_ESM_URL_SCHEME`） |

`Entry._init()` 捕获导入异常后只记日志并 return，所以该 entry 永远没有 fiber，preset 报：

```text
astra-mode (C:/.../astra-mode/lib/index.js): never started
```

→ 定义被标记 `broken` → 客户端 `presetOptions()` 只保留 `broken === undefined` 的项：

```js
presets.filter((preset) => preset.broken === void 0)
```

→ 模式从选择器彻底消失（但设置页卡片会显示上面那行原因，这是最快的诊断入口）。

**修复**：`presets/astra.patch.yml` 的 astra-mode 行改为 `file:///C:/...` 形式——这是标准 ESM 加载路径，实测可导入并导出完整 Cordis 契约。两轮修正的经过：先由相对路径改为 Windows 绝对路径（解决了 baseUrl 问题，但撞上 URL scheme 问题），第二次才改成 `file:` URL。同一补丁里的裸包名不受影响。

**回归检查**：`tests/validate_preset_path.mjs` 用观测到的真实 `baseUrl` 复算相对路径会落到哪里、实测裸绝对路径的 `import()` 报错，并断言当前声明两者都不依赖；`ASTRA_PRESET_PROBE_SPECIFIER` 可指向其他写法自检该检查本身有效。`tests/validate_preset.mjs` 同时拒绝这两种写法。

**教训**：文档里"patch 相对路径会转成 file URL"的说法不适用于 agent preset 的子行；给行内模块路径时，"绝对路径"不等于"可导入的 specifier"——Windows 上必须写成 `file:` URL。

## 工具做什么

`doastra_research` 有四个只读动作：

- `catalog`：skill 身份、6 个权威文件的存在性/字节数/SHA-256、各文件小节 id。
- `read`：逐字返回正文；不带 `sections` 时返回 `SKILL.md` 全文，带 `sections` 时读指定文件或小节。
- `rules`：八项必须交付能力 + 证据分层要求。
- `check`：五项确定性检查——`skill-integrity`、`claimed-links`、`version-backup`、`control-sentinels`、`write-scope`。

结论只有 `pass`/`fail`/`attention`。`pass` 的含义是"未发现与该条规则矛盾"，**不是**"科研结论成立"。工具每次返回 `boundary` 字段重申这条边界。

## 能力边界（必须与结论一起读）

- 不做门禁：不拦截 `write`/`pwsh`，不阻断发车或任何操作。是否遵守准则仍由 Agent 和用户决定。
- 不做科研判定：不判断训练成功、恢复无损、专家数据合格、学生学会或新颖性。
- `control-sentinels` 只核对源码里可读出的具体事实（按键函数的可能返回值、STOP 接受的作用域字面量、进程脱离标志），**不能证明不存在其他控制路径**。
- `version-backup` 只读本地 `.git`，不联网：能说明本地身份与 remote 配置，**不能证明远端已经收到推送**。
- 插件装在 profile 层，因此 desktop profile 下所有会话都能看到它；DSH 没有"按项目启用插件"的 patch 机制。
- 插件不替代根 `AGENTS.md` 的强制读取，也不替代按任务读取相关 references。

## 已验证 / 未验证

已验证（本次实际执行）：

- 网关单元与行为测试 38 项通过：目录与指纹、frontmatter、小节拆分、逐字读取与未知选择器、五项检查的正例与负例、工具 schema 与渲染。
- Astra 模式行为测试 27 项通过：两道门禁的命中与放行、项目外写入与不可判定情形一律放行、证据只认成功的整篇读取、会话隔离、fail 阻止提交、`ASTRA_GATE=off` 生效、策略文案完整性。
- patch 接线校验通过：两个补丁文件可解析（含 `!!js`）、相对模块 `../astra-mode/lib/index.js` 可导入且导出 `name`/`inject`/`apply`、preset 保留两行项目插件。
- 工具 schema 与安装的 harness 自身允许的关键字集对照校验通过（关键字集从 harness 内 `dsh-tools/lib/types/json-schema.js` 读出，不是手写清单）。
- 网关集成测试 8 项通过，且是在 `process.cwd()` 为 profile 目录的条件下运行，复现宿主真实环境：会话工作区优先、正文取自项目、检查项能读到项目源码。
- 安装/卸载/启停三条路径都实际操作过，均返回 `application: applied`；卸载后依赖与 bundle 项都被移除。
- **Astra preset 已热加载进运行中的组合**：实测把 `dsh.bundle.patch` 从单文件改为两文件列表、新增 `presets/astra.patch.yml` 后，停用再启用该 bundle 即让 `include:preset-astra` 出现在 loader 条目中（`status: schema`），无需重启应用。

未验证或需要注意：

- **`lib/` 下的实现改动仍需重启 DSH 桌面应用**：宿主进程缓存 ES 模块，停用再启用、卸载再安装都不会重新加载新代码。patch 文件与 preset 声明已实测可热加载，但 `astra-mode/lib/*.js` 的代码改动不在此列。
- **尚未用真实会话跑过 Astra 模式**：preset 行已注册进组合、配置已按 schema 解析、模块与行为已由 27 项测试覆盖，但"新建一个 Astra 会话并实际触发两道门禁"需要用户选择该模式后才能观察。判断方法：新会话的模式选择器里应出现"Astra 执行模式"；会话第一条实质动作前应先出现 `doastra_research(topic="read")`。
- 本会话仍在旧模块下运行（见上一轮交付说明）：当前 `doastra_research` 返回不含 `resolution` 字段即为旧实例，重启后恢复。
- 未在非本机环境验证；`check` 的 `control-sentinels` 依赖本项目现有的 `scripts/n9_monitor.py`、`scripts/n9_resume_support.py`、`scripts/n9_operations.py` 三个文件，它们被重命名或大改时检查会报 `skipped`/`attention`（这是设计行为，不是静默通过）。
- 插件没有版本门禁以外的兼容性声明；它不 import 任何 harness 包（以纯对象注册工具与 prompt section，schema 只用受支持子集），这是为了在 harness 升级时保持可加载。

## 后续可选动作

- **把 Astra 设为该 profile 的默认模式**：改 `agent-preset-registry` 的 `config.default` 或用户在界面里的默认选择即可，但会影响所有新会话的默认行为，需要用户确认后执行。
- 根 `AGENTS.md` 里已加一句指向本插件；是否再把"Astra 模式"写成推荐入口，属于用户偏好（`AGENTS.md` 中已有未提交改动，未代用户提交）。
- 如果希望把门禁范围扩到 shell 内的其它变更命令（例如 `git push`、批量删除），或希望有一个可查询会话证据状态的工具，属于更强的约束形态，需要用户另行确认后再做。

