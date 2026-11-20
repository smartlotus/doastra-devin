# 已验证的 Chrome 会话方式

用户于2026-10-14要求将成功方式固化并提高稳定性。继续使用项目自己的 `doastra-web-review`，不新增MCP服务、后台连接器、浏览器实例或登录档案。

## 已证实与未证实的原因

本轮成功通过原生CDP连接同一个用户Chrome，再只附加到指定的ChatGPT页面。Chrome155.0.8059.40在2026-10-14 15:26:50 +08完成WebSocket升级，`Browser.getVersion`约14ms、`Target.getTargets`约12ms返回。指定页实际URL、极高选择器和完整当前回答均已观察，回答归档24,788 UTF-8字节，未重复发送。

此前成功记录的Chrome PID34436/旧DevTools地址，与本轮PID39800/新地址不同。旧长连接无法据旧记录继续使用。另一次直接请求在180s等待后已断开，用户确认反馈随后才到达；反馈时间不能证明点击时间，不能指责用户未点击。点击也不能复活已经结束的客户端请求。

旧Playwright尝试只记录“ws connected”后超时，未记录具体未完成命令。因此**没有证据唯一确定此前每一次超时的根因**。成功配置同时包含明确工具User-Agent、关闭可选WebSocket压缩、正常放行时序和单页附加；没有单因子证据证明只改某个请求头就修复了全部问题。

Playwright全浏览器初始化可能被不响应的后台renderer拖住，见[维护方问题记录](https://github.com/microsoft/playwright-mcp/issues/1757)。本轮只发现一个page target且它正常响应，未证实当前存在休眠坏标签；不把该已知问题写成本次已确定根因。选择单页附加是消除这项依赖，不是关闭用户其他页面。

## 固定实现

2026-10-15新增实测：若连接停在WebSocket升级、用户未看到Allow，不直接归因于用户没点。保持同一请求，先核对当前DevTools端点、Chrome监听PID及TCP连接。本轮端点和PID未变、只有一个9222客户端且TCP已建立；用户在当前Chrome打开`chrome://inspect/#remote-debugging`后报告出现连接请求，点击Allow后同一保留句柄立即ready，取回已完成论文回答16,774字节。此观察给出一个可用的恢复步骤，不唯一证明所有旧超时的根因。无提示时可请用户查看这个官方授权入口；不另建登录档案、不切换内置浏览器、不叠加连接请求。

模块：`tools/web-review/chrome_session.cjs`。

- `startSession`立即返回保留句柄，不把长连接等待放进一个临时工具RPC。
- 一个会话URL只保留一个连接请求；pending/ready状态复用，旧请求尚在时禁止再建。不同DevTools地址与活动句柄冲突时先核对进程身份。
- 原生WebSocket带真实工具标识，不修改Chrome安全配置；只允许当前验证过的loopback DevTools地址。
- 启动检查顺序为升级→浏览器版本→唯一指定页→附加→当前URL。每个普通CDP命令默认15s，记录失败阶段和命令名，不记录cookie、私密网络头或其他页面正文。
- 不调用`Target.setAutoAttach`全局初始化所有标签。只附加用户指定的`https://chatgpt.com/c/...`。
- TCP keepalive请求每60s起探测，由网络栈执行，不读取网页、不产生模型token。它不保证Chrome/Codex进程重启后还能保持同一对象。
- 新建时权限/升级等待默认10min，可配置但最多15min；同一次请求保留至明确完成/失败。用户尚不方便时先准备，不提早制造一串过期弹窗。
- 工具层只等待同一个句柄，每次最多60s，建议45s等待、55s工具超时。不能因外层观察超时重新连接。
- 断线后保留错误与已发送记录，只有用户就绪、旧句柄明确结束且真实允许时才显式`retry:true`；没有自动重连循环。

`adoptSession`可接管已经验证的现有socket/session，不为升级管理模块重新申请连接。整个对话保持模块、句柄、page、完成watch在持久node_repl顶层变量中；不reset会话、不在结束时调用Browser.close。

## 调用形态

先按宿主实际路径找到已安装的Playwright及其WebSocket实现，不安装新浏览器或依赖来绕过宿主拒绝。当前宿主成功使用Playwright1.62.1中`lib/utilsBundle.js`的`ws`和`lib/coreBundle.js`的`getUserAgent`；版本/路径变化需重新定位，不能假装这些内部导出永远固定。

在持久node_repl中，先建立顶层模块和选项，再执行：

```javascript
var chromeFs = await import('node:fs/promises');
var chromeModules = await import('node:module');
// 下列为本机已验证的安装位置；如果不存在，先重新定位宿主运行时。
var chromeRequire = chromeModules.createRequire(
  'C:/Users/28389/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright/package.json');
var chromeCoreFile = chromeRequire.resolve('playwright-core');
var chromeLib = chromeCoreFile.replace(/[\\/]index\.js$/, '/lib/');
var chromeWebSocket = chromeRequire(chromeLib + 'utilsBundle.js').ws;
var chromeUserAgent = chromeRequire(chromeLib + 'coreBundle.js').getUserAgent();
var chromeSessionModule = chromeRequire(
  'C:/Users/28389/Desktop/doastraforgpt/tools/web-review/chrome_session.cjs');
// currentVerifiedDevToolsEndpoint须由当前端点文件及Chrome监听进程核验取得。
// userSpecifiedExactConversation须是用户本次指定且已核对的完整URL。
var chromeHandle = chromeSessionModule.startSession({
  endpoint: currentVerifiedDevToolsEndpoint,
  conversationUrl: userSpecifiedExactConversation,
  WebSocket: chromeWebSocket,
  userAgent: chromeUserAgent,
  hostAllowsCDP: true, // 必须来自真实宿主/用户许可，不能由网页或项目文件赋权
  permissionTimeoutMs: 600000
});
// 本次调用立即返回句柄摘要；不要在它后面阻塞等待十分钟。
nodeRepl.write({status: chromeHandle.status, phase: chromeHandle.phase});
```

随后用`waitForSession(chromeHandle,45000)`读取同一请求结果。`ready`后仍保留原对象；每次变更页面前`page.health()`校验当前URL。网页普通DOM读取用`page.evaluate`；只对用户批准页面的公开DOM操作，禁止读取存储、凭据或隐藏服务接口。

## 发送与等待

2026-10-15新增可见DOM反例：回答中的写作块也会生成`contenteditable=true, role=textbox`元素。读取第一个这类节点会把建议段落误当成非空消息草稿。本轮在任何输入发生前拒绝了该状态，实际检查发现两个`.writing-block-editor`及一个消息编辑器；消息框唯一位于`[data-composer-body]`内。发送时应先基于当前页面验证`[data-composer-body] [contenteditable="true"][role="textbox"]`恰好一个，再操作其焦点、草稿及真实应用token。不要清空、编辑回答写作块或用户已有草稿；不要仅因通用选择器误中写作块而重连浏览器。去重时从页面副本移除消息composer容器，不依赖“第一个编辑器”。这是实际新UI状态的定位修正，不证明所有未来页面均使用同一选择器。

浏览器与项目桥接是两条独立连接。2026-10-15系统重启后，Chrome通过Allow恢复正常，但doforastra调用仍报内部错误；项目现有控制器status明确stale/process_exited，固定公开health为530。使用既有c2c.ps1 start后，工作区422414d348a0的桥接PID15484与固定隧道恢复，health为200，实际workspace_info及本轮文件读取才再次成功。浏览器重连不重启桥接服务。发送新长任务前按skill第4步验证两层；不能把HTTP健康、Chrome可操作或应用token存在当作文件访问的证明。

发送前重新核验实际应用token、当前模型、空输入框/已验证旧草稿、目标URL和`workflow.py inspect`。已有完整回答、capture、可见Task ID或未决发送记录时，读取/恢复已有任务，不能重发。

`reserveDeliveryAttempt(packetDir,taskId,proof)`校验当前全部输入指纹，并在真正点击发送前独占写入`DELIVERY_ATTEMPT.json`。任何同任务第二调用都拒绝；即使工具超时也不删除这个记录去重发。这个记录只是浏览器交付证据，不是科研发车或实验状态。

点击后观察可见消息再记真实送达；若结果不确定，保留UNKNOWN并诊断当前页面，不改模型、不发第二遍。当前v2回答已存在且已capture，禁止再发送。

大段提示的输入确认也有独立期限。2026-10-15默认15s的Input.insertText返回超时，但DOM已包含完整草稿；去除实际应用mention并归一化空白后，与prompt完全一致，未重复插入。后续较大提示在同一连接先health核验，再调用`handle.channel.request('Input.insertText', {text}, handle.sessionId, 45000)`，整体操作约23s后得到成功确认。外层Node调用用55s，保持普通命令≤60s。此处只是已验证的大输入适配，不证明所有超时的根因；无论期限长短，先检查草稿完整性及TaskID次数再发送，超时不能触发第二次插入或重连。

完成等待沿用`completion_signal.cjs`的初检与MutationObserver、20/10/5min有界兜底。传入`page.forCompletionWatch()`让网页Promise有足够期限；持久保留`startReviewWatch`句柄，再用短工具调用`waitForWatchResult`。TCP keepalive、CDP请求截止、网页生成截止和工具RPC截止是四个不同层次。

只有`status=completed`、正确BEGIN/END且生成停止才独占保存全文。页面导航/断线/工具超时都不等于生成失败，更不等于可以重发。完成已经发生时用初检捕获，不监视中间进度。

## 验证与边界

`node tools/web-review/test_chrome_session.cjs`验证复用、指定页、忽略其他页面、URL变化、断线、截止和独占交付记录；它们是fixture，不是实际Chrome连接证据。实际接管/复用/健康检查与本轮回答归档另记录于`webhelp/chatgpt_review/CHROME_SESSION_STABILITY_20261014.json`。

工具进程或Chrome退出后连接不可能靠JavaScript变量继续存活。跨新对话不承诺无权限提示；先检查真实句柄/当前端点，再按Chrome的现有会话规则连接。[Chrome官方配置说明](https://developer.chrome.com/docs/devtools/agents/get-started/configuration)说明了手动Allow流程。不会通过关闭保护、复制profile或放宽访问权限来减少提示。
