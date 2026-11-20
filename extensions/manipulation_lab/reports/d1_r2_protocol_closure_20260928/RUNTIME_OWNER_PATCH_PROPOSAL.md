# Runtime owner patch proposal — exclusive-render scan counts an interpreter path

Prepared by: CubePlace Stage05/After03-05 executor · 2026-09-28 23:2x (+08)
**Not applied.** `src/manipulation_lab/runtime.py` is shared source that live runs bind their identity
to, and its digest is unchanged by this task (`ce5b41ae77f04fd7…`, lf). Apply it at a run boundary,
through your own release process, not over a running campaign.

## What is observed

`runtime.preflight(render=True, scope="shared_project")` decides who counts as a research worker by
matching keywords over the **whole joined command line**, interpreter path included:

`src/manipulation_lab/runtime.py:109-110`
```python
research = [r["pid"] for r in state["python_processes"] if r["command"] and not is_observer(r["command"]) and
            any(k in " ".join(r["command"]).lower() for k in ("spatial", "train", "eval", "n9", "manipulation_lab"))]
```

The CubePlace training interpreter lives in `.venv-train`, so **the directory name alone** makes any
process using it look like a research worker. Captured evidence, same script, two interpreters:

```
pid 33268  ...\manipulation_lab\.venv-train\Scripts\python.exe -B scripts/run_d1_deepline_arm_20260928.py d1_pool1   -> counted as research
pid 33720  C:\...\lerobot\so101-workspace\envs\so101\python.exe -B scripts/run_d1_deepline_arm_20260928.py d1_pool1 -> not counted
```

and a live refusal recorded at 23:11:

```
Cannot establish exclusive GPU/render ownership: unknown=[], research=[17700, 33268, 35980]
```

Consequence: an **idle control process** — a driver parked in its own wait loop, holding nothing — can
deny the GPU window to every other `manipulation_lab` run for as long as it lives, and the run that is
blocked cannot tell the difference between that and real GPU occupancy. Neither can the log, because
the scan reports PIDs and no basis.

## Proposed change, part 1 — stop matching the interpreter (minimal, no relaxation of intent)

Match the same keyword set over **argv[1:]** only. Genuine workers are named by their arguments
(`-m manipulation_lab train …`, `scripts/l1_visual_shift_eval_all.py`), and observers remain exempt
through the existing `is_observer` whitelist:

```python
research = [r["pid"] for r in state["python_processes"]
            if r["command"] and not is_observer(r["command"]) and
            any(k in " ".join(r["command"][1:]).lower()
                for k in ("spatial", "train", "eval", "n9", "manipulation_lab"))]
```

What this does **not** do: it does not remove any keyword, does not shorten the nvidia-smi check at
`:113-116` (any process listed as a compute app still refuses the window), does not touch the
main-project `STOP`/`campaign.lock` refusal at `:106-107`, and does not add a bypass, a scope escape or
a retry. A real worker child is still refused exactly as before. The only behaviour that changes is
that a process is no longer judged a worker because of the directory its interpreter sits in.

Reference implementation and tests already exist, isolated from runtime:
`d1_execution.command_is_worker` and `OwnershipClassificationTests`
(`test_the_interpreter_path_alone_does_not_make_a_worker`,
`test_a_real_worker_script_still_counts_as_a_worker`) — 93 tests green on CPU, no GPU import.

## Proposed change, part 2 — optional, report the basis

Have the refusal name *why* each PID blocks, using facts already available at that point: a PID in
nvidia-smi compute apps, the live `.runtime/worker.lock` holder (PID plus creation time), or an argument
match. `d1_execution.ownership_facts` implements exactly that classification and is what r2's own probe
uses today, so this is a refactor you can adopt at your pace rather than a new dependency.

## Identity consequence you must handle

Editing `runtime.py` changes the source bytes that `learning.identity(...)` binds into every run
manifest. Applying this patch therefore:

1. creates a **new** runtime identity — it must not be silently inherited by an open authorization, and
   any pending authorisation bound to `ce5b41ae77f04fd7…` becomes stale by its own terms;
2. must not be applied while a driver is running against it (the current r1 pool-1 driver qualifies);
3. should be verified with the existing lab suite plus one short CPU preflight, not with a live GPU run.

## What this task will not do

It will not edit `runtime.py`, will not restart or stop the live pool-1 driver, will not clear a lock or
a STOP marker, and will not narrow the exclusive check to let its own work through. r2's response to an
artifact-only block is to **stop and say so** (`blocked_by_control_plane_artifact_only`,
`attempt_consumed: false`), which is also why r2 no longer needs a four-hour reload loop to discover it.
