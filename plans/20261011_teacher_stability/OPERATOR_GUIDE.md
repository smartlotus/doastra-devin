# N16 operator guide

Exact run: `runs/teacher_stability_20261011`. Current PushT goal authorization covers this diagnostic once.

- Launch: `发车N16教师稳定性.bat`.
- Observe: `监控N16教师稳定性.bat`; Q closes observation only, no control keys.
- Pause: `暂停N16教师稳定性.bat`; safe boundaries are complete two-forward pairs, individual replay forwards and six scripted environment steps.
- Resume: `恢复N16教师稳定性.bat`; same run, same input hashes/seed values, cumulative attempted queries and active time. Complete pair/observation/forward artifacts are skipped; incomplete work may replay within the original allowance.
- Status: `查看N16教师稳定性.bat`.

Seven planned/nine attempted teacher calls and15 active minutes; no new reset, training or recovery rollout. Expected1–3 minutes from prior timings. Manual STOP remains effective. The detached worker uses existing GPU/render ownership; closing the monitor or launch window does not stop it. No App periodic heartbeat is created; the active goal checks near expected completion.
