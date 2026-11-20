# N15 operator guide

Exact run: `runs/late_supervision_20261011`. The automatic PushT goal authorizes the bounded chain. Launch is single-use; resume always targets the same registered run.

- `发车N15晚期监督.bat`: qualified acquisition → real-input features → model-blind fresh initial states → control/candidate6101 → control/candidate6102 →80 H6 episodes.
- `监控N15晚期监督.bat`: observation only; Q closes the monitor, no launch/pause/resume key dispatch. Shows actual stage, heartbeat age, updates/episodes, budgets and acquisition queries.
- `暂停N15晚期监督.bat`: scoped STOP. Safe boundaries are optimizer updates, feature windows, resets and six-step simulation replans. An in-flight DDPM forward must finish first.
- `恢复N15晚期监督.bat`: confirms old owner/dispatcher has exited, preserves completed stage hashes, model/optimizer/RNG checkpoints, atomic episode receipts and cumulative time/query ceilings. At most one unfinished collection/evaluation episode is replayed; finite replay allowance may be exhausted, which stops the run without expansion.
- `查看N15晚期监督.bat`: current run state and process identity.

The supervisor is detached through the tested project Windows job-breakaway helper. Closing launch or observation windows does not own the worker. GPU/render stages remain serial using existing ownership and resource admission; independent CPU work and light desktop GPU contexts may coexist. A data qualification failure terminates before feature extraction and training. Failed or budget-exhausted runs are retained. Automatic goal monitoring never clears a manual STOP.

Budget: acquisition20min/154 attempted teacher chunks; features10min; fresh pool5min; each of four matched1000-update arms15min; evaluation60min. Total155 active minutes, expected20–30 minutes. Resource waiting is reported separately. The current goal waits near expected completion rather than using a periodic App heartbeat.
