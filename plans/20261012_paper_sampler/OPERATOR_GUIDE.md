# P1 supplementary sampler controls

Exact run: `runs/paper_sampler_20261012`. Frozen scientific design: `RESEARCH_PLAN.md`; prepared identity: `CONTRACT.json`. The scientific comparison has100 valid retained P1 states,DDIM25,no new training,and17011 attempted calls total including111 cost calls and200 recovery allowance. Time is an estimate, never a scientific failure threshold.

Root user entries: `发车论文加速教师对照.bat`, `暂停论文加速教师对照.bat`, `恢复论文加速教师对照.bat`, `监控论文加速教师对照.bat`, `查看论文加速教师对照状态.bat`. The monitor is read-only; Q closes it without stopping the worker. Run identity and actual owner/dispatcher PID+creation are shown by status. An old heartbeat alone does not prove a dead process.

All controls use `scripts/run.ps1 fte-module research.p1_closeout.pipeline paper-sampler ACTION`. New launch rejects an existing run. Resume binds this exact unfinished run, verifies sources/inputs and skips checksum-verified committed episodes. Completed runs cannot resume; depleted work budgets cannot be implicitly increased. Global STOP and an active owner remain refusals.

Pause requests can arrive at any time. The ongoing episode finishes and commits before pause (at most1000 controls/167calls, normally about1--3minutes depending on measured load); the TUI distinguishes pending from paused. The fixed111-call timing probe is also a complete safe unit. This preserves completed work without redoing it merely for a manual pause. A crash can require recomputing its unfinished unit, debiting every attempted call. Check the cumulative ledger before resume; the200-call allowance is finite and is never reset.

Detached execution reuses the tested project spawn,owner,andGPU-admission primitives. It is independent of the Agent and TUI. Serialized GPU/rendering remains required; another verified owner queues this work rather than being killed. Failure evidence and exact re-entry stay in this run. No automatic recurring app task is installed.

Native acceptance: `reports/paper_sampler_20261012/NATIVE_ACCEPTANCE.json`,two real12-control comparisons and cost microprobes,10 attempted DDIM calls total. CPU checks verify frozen-contract widening refusal and actual attempt ceilings. These checks qualify this serving/control path and are not formal scientific results or real-robot validation.
