# N17 operator guide

Exact run: `runs/renderer_context_20261011`; four fixed apparatus/history cells, four planned/six attempted reference forwards,20 active minutes. Expected2–4 minutes. Zero new reset seed, training or recovery continuation.

- Launch: `发车N17渲染上下文.bat` creates this run once.
- Observe: `监控N17渲染上下文.bat`; Q closes observation only, control keys have no dispatch path.
- Pause: `暂停N17渲染上下文.bat`; STOP is checked every six scripted steps and between forwards/cells.
- Resume: `恢复N17渲染上下文.bat`; exact run, immutable source/input closure, submitted cells retained, finite attempted-query/time budget. Incomplete cells may replay with new durable attempt IDs; exhausted ceilings stop without expansion.
- Status: `查看N17渲染上下文.bat`.

The worker is detached via the existing Windows job-breakaway path. Existing project GPU/render ownership remains serial; no user or branch process is killed. Manual STOP remains effective and is not cleared by goal observation. The active goal waits according to expected completion without creating a periodic App heartbeat.
