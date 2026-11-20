# Training budget audit `timing_001` delivery

## Current state

B0 historical timing reconciliation, B1 budget/exit repair and B2 targeted verification are complete. The bounded engineering microprofile was **not started**: the branch GPU preflight found two non-excluded compute entries despite 0% GPU utilization. B3's repeat-effect proposal depends on a credible short profile and is therefore not yet written. Experiment `sampling_20260924_002` remains immutable and non-comparable.

## What the evidence establishes

- The old balanced run was already 16.578 seconds above its 300-second cap when its final checkpoint sampled elapsed. The checkpoint-entry-to-report tail added 7.312 seconds. Its step 200→249 checkpoint interval took 181.610 seconds for 49 further committed updates. Historical records do not identify the component responsible for that slowdown.
- V2 training now records process wall time and a monotonic active-time ledger, reserves time *inside* each cap before admitting an update, and does not start final validation on a budget or pause exit. It preserves a complete checkpoint if an indivisible operation exceeds the cap and reports the true overrun.
- Reports distinguish update count, committed checkpoint, budget compliance and final-validation completeness. The two-arm comparator checks each arm and the pair's frozen total cap before inference. The sampling TUI shows the budget state and nullable validation without marking an overrun green.
- The new source changes stage timing and exit/report control. Dataset contents, sampling probabilities, model structure, task success definition, old run hashes and the historical CubePlace 0/20 result were not changed.

## Artifacts

- `BASELINE.json`: exact historical inputs and matching source/trace/report-copy hashes.
- `TIMING_RECONCILIATION.json`: every committed checkpoint's CPU-loaded timer, wall-clock anchors and uncertainty limits.
- `ISSUE_REGISTER.md`: confirmed implementation defects and unproven performance candidates.
- `BUDGET_CONTRACT.md`: v2 clock scope, measured admission margins, recovery and result status.
- `TEST_EVIDENCE.md`: targeted logic, real CPU ACT and comparator/TUI verification.
- `MICROPROFILE_SPEC.json` and two `configs/budget_microprofile_20260924_001_*.json` files: a prepared two-arm, 20-update engineering profile with 60 active seconds per arm and a 180-second whole wall window. Their new run paths do not exist.
- `../../../Start_Budget_Microprofile.bat` and `../../../scripts/run_budget_microprofile.py`: one-click Windows entry and one-shot supervisor. Static identity, seeds, dataset, branch STOP/lock and GPU checks run before a worker starts. The supervisor calls `scripts/run.ps1 train` for each arm, displays lightweight progress, guards the shared wall window and requests a safe STOP at the deadline or Ctrl+C.
- `LAUNCHER_RECEIPT.json`: the exact BAT, supervisor, candidate specification and config SHA-256 values, plus read-only/static test status. The BAT has not been clicked or executed for training.
- `RESOURCE_PREFLIGHT.json`: the blocked launch attempt. `MICROPROFILE.json` does not exist and must not be inferred from this file.
- `source_archive_review/`: two source files extracted from the identical old source archives for review only; they were not executed.

`BASELINE.json` records the workspace `learning.py` hash **at the B0 capture time, before B1 changed that file**. The extracted archive files remain the exact old training source. The current v2 source intentionally has a different identity; it cannot be used to resume the old capped balanced run.

## Exact next entry

The user requested an operator-triggered start. This delivery does not run the BAT or start any formal effect experiment. The next runnable step is the bounded **engineering** microprofile. Double-click `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/Start_Budget_Microprofile.bat` when ready. The visible window performs static and branch GPU preflight before launching a worker; it exits with a clear refusal if the gate fails. A direct `python scripts/run_budget_microprofile.py` call without `--launch` is a read-only static check.

The failed GPU snapshot listed `QQ.exe` and an `[Insufficient Permissions]` compute entry; no process was stopped. A 0% utilization reading alone does not pass while non-excluded compute entries remain. The BAT checks only the branch worker lock/STOP, frozen configs and identities, and branch GPU gate; it does not inspect or control N9. Once the gate passes, it launches only the two **new** microprofile run paths in the frozen order, uniform then motion-balanced, through `scripts/run.ps1 train`. It gives the pair one monotonic 180-second wall window and each arm 20 updates/60 active seconds. Ctrl+C requests a branch-local STOP and waits for the worker to commit its last full step. Actual partial or overrun statuses are preserved; it does not increase a cap or continue `sampling_20260924_002_balanced`.

After this engineering profile, write `MICROPROFILE.json` with actual timings and evidence. Only if those measurements and the exit contract are credible should B3 create `REPEAT_EXPERIMENT_PROPOSAL.md`. This delivery contains no new sampling-effect metric, student-learning result, rollout result or generalization claim.
