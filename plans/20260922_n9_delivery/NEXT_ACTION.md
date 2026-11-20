# Remaining N9 acceptance

Prepared 2026-09-22. This document and its configuration authorize no rollout, freeze or launch.

The source audit and reporting repairs are delivered in
[DELIVERY.md](../../reports/n9_delivery_20260922/DELIVERY.md). Do not repeat N8 training, recreate the
existing 80-episode recovery campaign or overwrite its evidence.

## One remaining real behavior

The existing recovery campaign paused at 2/4 complete cells, with 40/80 episodes. Its first ten
Diffusion records were snapshotted while the second batch was already running. That demonstrates
campaign recovery and stable committed bytes, but not a cell halted at 10/20 and then continued.

The earlier readiness receipt explicitly discloses this limitation but accepts campaign-level recovery.
The subsequent project assessment retains the stricter intra-cell criterion. This is an acceptance
scope difference, not a claim that the existing 80 records failed integrity.

## Prepared bounded recheck

- Config: [RECOVERY_RECHECK_CONFIG.json](RECOVERY_RECHECK_CONFIG.json).
- New development directory: `.runtime/n9_intracell_recovery`.
- Two fixed models, two conditions, 20 resets each: 80 episodes; seeds 90940–90959.
- Estimate about 30 active minutes; total development cap 2 active hours, each cell 0.5 hour.
- One GPU worker. No training, no formal reset window, no change to the formal 78-cell matrix.
- Confirm the reset window remains unused and no coordinator or child is active before starting.

After the operator explicitly authorizes this recheck, use the existing project interpreter and the
contained environment documented in `scripts/run.ps1`:

```text
python -B scripts/n9_spatial_eval.py --launch --rehearsal --authorize-rehearsal --config plans/20260922_n9_delivery/RECOVERY_RECHECK_CONFIG.json --control-root .runtime/n9_intracell_control
```

Request STOP while the first Diffusion batch is still running. Do not wait for the tenth episode to
commit: the second batch may already have passed its boundary check by the next external poll. Observe
the Diffusion child starting, allow checkpoint loading and inference to begin, and issue the pause well
inside its roughly five-minute batch duration. A pause before the first batch may yield 0/20; that is
not the required intermediate state and does not count as acceptance.

```text
python -B scripts/n9_spatial_eval.py --pause --control-root .runtime/n9_intracell_control
```

Before resuming, preserve a receipt showing child exit 3, no live child, inactive campaign clock,
exactly 10 of 20 Diffusion records, no gate for that cell, and hashes for every committed record,
trace, job table, manifest and batch table. The receipt must describe the halted state, not a snapshot
taken while another batch is still active.

Resume with the same launch command and configuration. The authorized start clears only this
development control marker after acquiring the project lock. Verify 80 unique records, all cell gates,
unchanged committed bytes and batch membership, complete job coverage and cumulative active time.
Keep all old evidence unchanged and publish the outcome even if the criterion was not reached.

## Then

Update the strict readiness receipt from the actual recovery evidence. Formal freeze and formal launch
remain separate explicitly authorized actions; configuration flags alone are not authorization.
