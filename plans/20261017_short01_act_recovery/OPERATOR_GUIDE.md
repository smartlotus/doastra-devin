# Current ACT lineage controls

The first formal run is closed INCOMPLETE. Its older SHORT01_ACT controls remain historical and do not recover the new lineage. Current run is `runs/short01_act_recovery_20261017`, controlled by `operations/short01_act_recovery/entry.ps1` and the named `*_SHORT01_ACT_RECOVERY.bat` files. No Launch action is supplied: this one accepted lineage has already been launched, and cannot be recreated by double-clicking.

Status and Monitor read the actual current run. Monitor is read-only; Ctrl+C closes observation only. Pause writes the scoped STOP; training completes the active update/diagnostic and saves full state; evaluation finishes the active episode. Resume requires a clean training PAUSED cursor. ResumeEvaluation requires PAUSED_EVALUATION. An unclosed reservation or INCOMPLETE marker refuses continuation and retains evidence.

Evaluate requires both fixed5000 endpoint hashes and completed training budget before dispatching the accepted profile/evaluation module. Profile is four fresh child processes, parent-budgeted111queries each; the CPU parent owns the cumulative ledger and child result directories have their own ownership. Rendering and modelGPU work remain serial. Ordinary launch/status messages are not capability or paper completion claims.

The current native observer saves process-exit reports; it cannot automatically wake a stopped AI conversation. The active execution AI must consume completion and continue the next scientific stage. No timer or new model controller is installed. Application/host restart requires checking the sole `.ops/PROJECT.md` and exact run/process, not issuing repeated launch commands.
