# G1 noise-removal controls

The registered run is `runs/g1_noise_removal_20261013`. This test reuses the
original G1 endpoints; it performs no training and requests no teacher actions.
The 80 episodes compare original sampled chunks with categorical component
centers on the same 20 fresh eligible physical initial states.

| User entry | Action |
|---|---|
| `发车G1去噪对照.bat` | Launch the frozen new run once; duplicate launches are refused |
| `暂停G1去噪对照.bat` | Request scoped STOP; committed episodes remain intact |
| `恢复G1去噪对照.bat` | Resume this exact unfinished run after checking ownership and identity |
| `监控G1去噪对照.bat` | Open the existing read-only TUI; closing it leaves the worker running |
| `查看G1去噪对照.bat` | Read current state and owner/dispatcher liveness |

Observe `episodes_done / episodes_planned`, actual model, reset, heartbeat and
call ledger. The controller records RUNNING, WAITING_RESOURCE, PAUSED, AUDITING,
FAILED or COMPLETE. AUDITING includes saved-conditioning inference on the same
required NVIDIA GPU. COMPLETE requires all episodes and raw audit to pass;
it does not assert that the scientific hypothesis is supported.

Pause is checked before inference and at replan boundaries. The last unfinished
episode can be recomputed; its attempted calls stay charged. Completed units
are checksum-verified and skipped. This is episode-boundary recovery, not an
arbitrary simulator-instruction snapshot. The native proof checks eight units
continuously versus one committed unit followed by exact resume, including
unchanged committed file bytes and no repeated committed forward calls.

The exact cap is 13,600 attempted policy calls, including a 240-call replay
allowance. Elapsed time is advisory. Budget exhaustion retains the original run;
resume does not grant additional calls. A global manual STOP is never cleared
by this stage. Do not remove locks, STOP files, receipts or checkpoints by hand.

Agent preparation uses `operations/chunk_mixture/entry.ps1` actions `rehearsal`,
`materialize`, `prepare`, then `launch`. Those are separate steps: native
qualification uses already observed P1 states; fresh state materialization
uses geometric eligibility without policy calls. The controller is detached
using the existing project launcher and does not depend on the TUI or chat.

No new recipe, extra seeds or confirmation run is automatically authorized by
a positive result. Read the fixed decision table in `RESEARCH_PLAN.md` and the
complete raw report before allocating a further research cycle.
