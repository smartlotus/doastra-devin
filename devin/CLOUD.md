# Resume cloud work from its existing runbook

The project normally uses Colab for intensive training, collection and evaluation. Drive keeps the large environment archives, inputs and complete training checkpoints. The transfer repository carries the code, frozen plan references, evidence indexes, and tiny results needed to coordinate.

## Establish the exact continuation

1. Read [.ops/PROJECT.md](../.ops/PROJECT.md), [the continuation brief](CONTINUATION.md) and the assignment for this run. Obtain an explicit transfer for a named active run before assuming its control. Verify the previous owner's latest provider receipt, active worker or terminal commit, STOP state, consumed budget and release obligations against the actual provider. Historical scope closeouts remain closed.
2. Use the original contract or an authorized successor with an explicit job scope, exact inputs, code fingerprints, archive IDs, seed allocation, cost ceiling and stop condition. Use the prior owner's receipt to resolve the exact Colab assignment. An unrecognized alias or transient read failure requires reconciliation with the original owner before retrying a mutation.
3. Use the [Drive index](evidence/ARTIFACTS.md) and its read-only metadata probe to locate the verified originals. Mount or stream archived objects inside the designated compute or publishing runtime. Local Devin storage is for a few compact receipts and source files. Train against the exact remote environment and place each durable checkpoint in its assigned Drive location. Verify original bytes in the cloud and independently read back metadata before release. Record training state identity, archive size and digest, provider receipt, release confirmation and checkpoint location.

## Linux operator entrypoints

Use the approved account's native Colab CLI on Linux and keep credentials outside the checkout. The historical known CLI dependency lock is at `scripts/colab_cli_20261020/requirements-cli.lock`. Install it only for a delegated provider role and inspect the live installed CLI's subcommand help before acting. The general command shapes and verified boundaries are in the [project Colab CLI skill reference](../.agents/skills/doastra-colab/references/cli-and-sources.md). Start with the read-only account and exact session commands below.

```bash
colab --help
colab sessions
colab usage
colab status -s "$DOASTRA_COLAB_SESSION"
python3 -B devin/evidence/check_drive.py --help
```

`DOASTRA_COLAB_SESSION` comes from the current owner and actual provider binding. New compute will use the original package's allocation, upload, execute, archive and release route. `colab new`, `colab exec`, `colab upload`, `colab drivemount` and `colab stop` are provider mutations. They require that run's approved envelope, one owner and current evidence that the transition is admissible. Keep selected Colab VM storage transient. Archive workers can also use the original project's Drive API publisher in the approved provider. Retain at least the complete last confirmed checkpoint and the previous valid generation, according to the contract.

### Existing Windows control and Linux successors

- **Active B conditional feasibility.** The original owner continues to use `reports/ab_b/B02b/near_goal_intervention/colab/prepare_conditional_pilot.py --start-root N`, `audit_conditional_pilot.py N` and `summarize_conditional_pilot.py` from its original Windows worktree and runtime state. `N` is the next admitted index in the frozen plan. The dispatch imports the original WSL transaction and Windows account bridge. Keep it on that owner host for this frozen run. The shipped scripts are code references. Do not run them against a different checkout layout. A future cross-host release requires the same recorded assignment identity and coordination with the original guard, followed by the existing exact archive and release checks. The complete B status is in [.ops/PROJECT.md](../.ops/PROJECT.md).
- **New, explicitly scoped Colab successor on Linux.** Reuse the existing job contract, remote worker/packaging scripts and official provider lifecycle in `scripts/colab_maintenance_20261021/runtime/lifecycle_v2.py`. Bind the wrapper to native Colab CLI or its approved SDK instead of the Windows/WSL credential and locking adapters. Prepare on the task branch and qualify the actual setup, exact identity, observe, archive and release before a paid scientific stage. The original Windows wrappers remain the reference implementation for these guarantees. Restore verified assets in Colab from the exact Drive objects. Continue from the last committed checkpoint only if model, optimizer, scheduler, RNG, sampler, data and its frozen identity are present. A new provider path gets its own qualification receipt. The initial portable smoke only exercises the development checkout and portable evidence checks.
- **Historical pipelines.** `scripts/run.ps1`, Windows B1 control wrappers and N9 BAT launchers remain suited to the original owner host. `scripts/colab_cli_20261020/README.md` documents the historical CUDA and native environment restore paths. The existing Colab worker, Kaggle exact-version artifacts, publishers and stores are preserved as source. Archived ACT comparison and A scoped closeout work stay closed unless a new, independently scoped follow-on is authorized. Use tokens and account grants provided by the operator through the original provider's approved sign-in.

See [doastra-colab](../.agents/skills/doastra-colab/SKILL.md) and [cloud-direct-write](../.agents/skills/cloud-direct-write/SKILL.md) for operational cases, exact versions, recovery and closeout.
