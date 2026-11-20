# N32 exact-run operation and reproduction

Scientific run: `C:/Users/28389/Desktop/doastraforgpt/runs/failure_recovery_20261012`. Read RESEARCH_PLAN.md and CONTRACT.json. Do not infer a latest run or modify N31/N30.

User BATs: 准备N32真实失败可恢复性.bat, 发车N32真实失败可恢复性.bat, 暂停N32真实失败可恢复性.bat, 恢复N32真实失败可恢复性.bat, 查看N32真实失败可恢复性.bat, 监控N32真实失败可恢复性.bat. Monitor is read-only; Q closes observation, not the worker. Resume binds this exact unfinished run, refuses exhausted fixed work and never automatically removes manual STOP. A root STOP stays retained.

CLI uses the existing operations profile: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File operations/failure_recovery/entry.ps1 -Action <Tests|UpstreamAudit|Rehearsal|Prepare|Launch|Pause|Resume|Monitor|Status|Audit>`. Monitor accepts -Once. Tests/old-state Rehearsal are engineering, never scientific data. Completed Rehearsal is write-once and not rerun. Source/raw result Audit changes only derived report files, not experiment state.

The detached supervisor owns bank then evaluation. Existing worker_session/ProjectLock/resource admission serialize GPU and rendering; native-lab/user processes are preserved. Parent snapshots and persistent logs show phase/error/owner identity. Check PID plus creation time before controls; heartbeat age alone is not death.

Bank: scripted source prefixes only, complete actual cut physics and two-frame camera/joint input saved before any reference outcome. Evaluation: source prefix replay, identical first banked input for both arms, then genuine live observation. Exact1000-action original horizon remains. Teacher raw16[1:7] and only physically executed lanes are retained. Query_attempt ledger reserves before denoising; partial failure does not buy a replacement sample. Resume skips committed episodes and replays existing query outputs when physics/joints agree, recording archived versus live image equality. Uncommitted episode/prefix simulation may recompute; cumulative elapsed and sampling/forward counters remain. This does not promise immediate arbitrary-step simulation restoration or bit-identical live pixels across renderer histories.

Scientific134 teacher attempts and134 student forwards are hard. Four episodes have at most400 continuation actions each; bank/scripted prefix work and any resume replay are separate simulation cost. Nominal elapsed is advisory, not new sampling authority. No new training, reset selection, helper, confirmation or public release.

Raw evidence: bank/units/bank; evaluation/units/evaluation; evaluation/units/teacher_queries; evaluation/attempts; teacher_query_ledger.json and budget_ledger.json; parent PIPELINE_STATE/RESULT/DISPATCH/logs. Source checkpoints are fixed N30 candidate6101/6102. Reports and raw-recomputation manifest live in `reports/failure_recovery_20261012/`. Git backup covers source/contracts/small evidence indexes; large raw inputs and checkpoints remain local.
