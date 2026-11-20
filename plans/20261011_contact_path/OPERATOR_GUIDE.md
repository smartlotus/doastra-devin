# N19 operator guide

Exact run: `runs/contact_path_20261011`. Five immutable action paths are replayed,4340 agent actions total, zero neural action query/reset seed/training.20 active minute ceiling; expected1–3 minutes.

- Launch: `发车N19接触路径.bat`.
- Observe: `监控N19接触路径.bat`; Q closes observation only, no control-key dispatch.
- Pause: `暂停N19接触路径.bat`; observed every six agent actions. The current original physics substep and its read-only observer finish first.
- Resume: `恢复N19接触路径.bat`; same frozen source paths/run/budget; submitted replay units skipped, one incomplete path may replay from reset under the original active-time cap.
- Status: `查看N19接触路径.bat`.

The in-process observer calls the original mj_step once and reads contact force without adding a forward or modifying native model/data. It is restored on exit. Every source action/state trajectory is checked; a mismatch stops as technical failure. All physics substeps after600 are covered and counted. Opposing simultaneous contact moments are summed before taking an absolute net impulse; robot contact forces are not mistaken for total table/gravity wrench.

Detached worker lifetime, existing serial GPU/render ownership, scoped manual STOP and read-only TUI remain. No periodic App heartbeat is created; the active goal waits near expected completion. The new force trace is a diagnostic acquisition, not a reconstruction of missing old force arrays or a new policy success outcome.
