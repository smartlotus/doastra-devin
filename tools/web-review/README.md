# Project ChatGPT review packets

`workflow.py` prepares prompts and preserves responses for the project-owned [skill](../../.agents/skills/doastra-web-review/SKILL.md). It does not control the browser, call a model API, launch experiments, or certify review findings. `chrome_session.cjs` manages an explicitly authorized existing Chrome CDP connection to one specified conversation; it creates no browser, profile or MCP service.

Research strategy modes: `--kind direction` compares research routes against primary literature and competing explanations; `--kind decision` challenges the current recommendation and proposes continue/change/diagnose/observe/stop or UNKNOWN. Both require a complete positive/negative evidence ledger, a strongest counterargument, a minimal discriminating experiment and outcome-dependent decisions. Cost estimates are proposals, not runtime budgets. Research discussion defaults to Chinese; publication snippets remain professional English. See [the project decision guide](../../.agents/skills/doastra-web-review/references/research-decisions.md) for inputs and consultation timing. These modes use the existing response/capture path and do not launch research or add a scheduler.

```powershell
python tools/web-review/workflow.py prepare --id paper_citations_20261013 --kind citations --file papers/20261008_task_representation/submission_ral/revision_20261012/manuscript.tex --question "Check the three specified citations against primary sources."
python tools/web-review/workflow.py inspect --id paper_citations_20261013
python tools/web-review/workflow.py capture --id paper_citations_20261013 --input webhelp/chatgpt_review/paper_citations_20261013/copied_answer.txt --url https://chatgpt.com/c/ACTUAL-CONVERSATION-ID --model "MODEL OBSERVED IN THE UI"
python tools/web-review/workflow.py bibliography --file papers/20261008_task_representation/submission_ral/revision_20261012/manuscript.tex
python tools/web-review/test_workflow.py
```

For copying the prompt or capturing a copied answer, [clipboard.ps1](clipboard.ps1) uses the Windows clipboard. The copy action replaces clipboard text because the user expressly requested this copy/paste workflow. Capture reads it without opening a browser. It still requires the observed conversation URL and actual model. Never use synthetic replies as browser evidence.

```powershell
powershell -NoProfile -File tools/web-review/clipboard.ps1 -Action copy -TaskId paper_citations_20261013
powershell -NoProfile -File tools/web-review/clipboard.ps1 -Action capture -TaskId paper_citations_20261013 -ConversationUrl https://chatgpt.com/c/ACTUAL-CONVERSATION-ID -ObservedModel "MODEL OBSERVED IN THE UI"
```

The capture preserves UTF-8 bytes from file/stdin. Markers bind the answer to the task but do not prove workspace access, completed generation, browsing, source correctness or scientific validity. Those require host observations and local primary-source verification, recorded in `LOCAL_REVIEW.md`. `inspect` rechecks input digests and the raw-response digest. Stale responses remain preserved and must not be treated as reviews of changed inputs.

Use a new task ID for a revision or retry that produces a different answer. Prompt/response files are never overwritten. Credentials, browser profiles, raw experimental checkpoints and unrelated personal documents are outside this workflow. There is no background polling or scheduler.

If Windows blocks an unsigned clipboard helper, use file/stdin capture through Python and the host's supported clipboard/browser tools. Do not change execution policy or security settings to run this helper. The clipboard wrapper has not been exercised against a real ChatGPT response in the initial delivery.

Live acceptance on2026-10-13 completed through the user's existing Chrome and actual doforastra selection; see [the receipt](../../webhelp/chatgpt_review/LIVE_DELIVERY_20261013.md). The verified route used the existing browser WebSocket and the user's per-connection Allow approval, not the clipboard wrapper. The copied full response and source links are preserved in the project task directory. For Windows command-line metadata, use the observed English model label when available; the actual answer itself is captured as UTF-8 bytes.

The review directory's Git attributes disable newline conversion for raw responses/copies. Rendered response whitespace is intentionally retained; it must not be trimmed to satisfy prose formatting checks. Verify the response blob digest after backup so a later checkout can still pass the capture integrity check.

## Retained Chrome session

See [the stable-session protocol](../../.agents/skills/doastra-web-review/references/chrome-session.md). `startSession` immediately returns one retained handle; repeated calls reuse a pending or live connection. It checks the browser protocol and attaches only the exact requested ChatGPT page, avoiding global initialization of unrelated targets. `adoptSession` keeps an already successful channel instead of reconnecting. TCP keepalive does not poll web content. A fresh permission/upgrade wait defaults to ten minutes; ordinary CDP commands and outer tool waits have separate bounded deadlines.

Keep module/handle/page/watch in persistent Node bindings. Use `waitForSession(handle,45000)` with a tool timeout greater than that wait. `page.health()` verifies the unchanged URL before actions; preserve the actual app and model. `reserveDeliveryAttempt` checks scoped input hashes and creates a write-once journal before clicking Send, refusing previously attempted/captured/visible tasks. No automatic reconnect or resend is implemented.

Run `node tools/web-review/test_chrome_session.cjs` for reuse, target scope, stale/navigation/timeout and exclusive-delivery safeguards. Live adoption and existing-response capture are separate evidence. Chrome or tool-process exit still requires a real new connection and its approval; this module is not an OS-persistent daemon.

## Completion waiting

`completion_signal.cjs` watches only rendered response DOM in an existing authorized page. `waitForCompletedReview(page, taskId)` resolves when the actual answer has exactly the matching BEGIN/END markers and the observed Stop control has disappeared. It rejects prompt templates and ambiguous/mixed task markers. A MutationObserver supplies the local completion event; this is not a callback from the web model or a new network service.

The watcher first checks for already completed output, then waits for DOM events. At 20, 10 and 5 minute deadlines it re-subscribes with one initial check. There is no periodic progress extraction. After the default total 35 minutes it returns a diagnostic status without sending another message. Page navigation/connection failures return immediately; the caller diagnoses the existing page rather than silently reconnecting.

Use `startReviewWatch(page, taskId, {onResult})` in a persistent top-level binding: it returns immediately and retains the completion Promise. The callback should durably save the full result with exclusive file creation after the completion checks. Retrieve its result using `waitForWatchResult(watch, 50000)` in yielding calls, each bounded to 60 seconds. A pending result keeps the same observer and does not extract UI progress. This avoids holding one MCP RPC beyond the observed 300-second transport limit. A tool timeout alone does not cancel the retained watch; check its object and durable output before recovery, never resend automatically. Callback failure is `delivery_error`, distinct from web completion. Browser/page and watch must stay alive in the existing session; this is not an OS-persistent service or a web-model webhook.

Run `node tools/web-review/test_completion_signal.cjs` for incomplete/template/wrong-task safeguards, observer cleanup, initial versus mutation completion, timeout/navigation and finite wait-schedule checks. These fixtures do not constitute live-browser acceptance. The real response archive remains the evidence for a completed review.
