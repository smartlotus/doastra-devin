# N14 operator guide

Exact run: `runs/late_reachability_20261011`. The current automatic PushT authorization covers its bounded launch; do not launch it twice.

- Launch: `发车N14晚期可达性.bat` creates the registered run once.
- Observe: `监控N14晚期可达性.bat`; Q only closes observation, all control keys are ignored.
- Pause: `暂停N14晚期可达性.bat`; STOP is observed at the next six-step replan or between units. A running DDPM query completes first, so immediate stop at an arbitrary instruction is not promised.
- Resume: `恢复N14晚期可达性.bat`; retains this exact run, all submitted episode checksums, attempted-call counts and cumulative time. At most one unsubmitted episode needs replay from its reset. The original20-call replay allowance is finite; exhaustion stops without extension.
- Status: `查看N14晚期可达性.bat`.

Workers are detached using the existing Windows job-breakaway dispatch helper. A closed monitor or completed launcher does not own worker lifetime. The existing project GPU/render lock and native-lab exclusion handle resource conflicts; observers and CPU analysis may coexist. Manual STOP cannot be consumed by automatic goal monitoring. Human controls and read-only observation remain separate.

Result audit after completion: `python -B -m research.mainline_late_audit` with the project runtime environment. The goal waits according to measured work and expected4–9-minute completion, without a periodic App heartbeat. The stage records six episodes,30 active minutes,221 attempted teacher calls, zero training and no new resets. None of these engineering checks establishes a learned method.
