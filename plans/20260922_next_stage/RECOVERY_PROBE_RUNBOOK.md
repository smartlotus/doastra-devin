# Scheduled intra-cell recovery check

Prepared, not executed. The configuration is [RECOVERY_PROBE_CONFIG.json](RECOVERY_PROBE_CONFIG.json).
It preserves the previously proposed 80-episode development scope, reset window 90940–90959,
two-hour total cap and `.runtime/n9_intracell_recovery` directory. Formal freeze refuses this
development-only configuration. An explicit operator rollout instruction is still required.

## Start only under that instruction

Check the exact directory, project lock and source identities before starting; do not overwrite prior
evidence or run another GPU worker. Use the read-only interpreter and contained process environment
from `scripts/run.ps1`. No manual pause timer is needed:

```text
python -B scripts/n9_spatial_eval.py --launch --rehearsal --authorize-rehearsal --config plans/20260922_next_stage/RECOVERY_PROBE_CONFIG.json --control-root .runtime/n9_intracell_control
```

The registered first Diffusion batch commits ten records. The development probe then writes
`recovery_pause_request.json` and the isolated STOP marker. The ordinary next-batch check raises
PAUSED; the coordinator must exit 3 with no children or active clock. No second batch is started.

## Capture the halted state before resume

```text
python -B scripts/n9_recovery_check.py --capture-paused --run .runtime/n9_intracell_recovery --config plans/20260922_next_stage/RECOVERY_PROBE_CONFIG.json --out reports/n9_intracell_recovery/PAUSED_SNAPSHOT.json
```

The command refuses live state, a completed target cell, missing prior cells, changed source/config,
wrong batch membership or corrupt committed records. It writes its snapshot once and does not clear
STOP. Preserve a refusal; do not edit the evidence to make it pass.

## Resume and verify

Repeat the authorized start command with the same config and paths. The coordinator clears the
isolated marker under the existing contract. The completed first batch is reused, so the scheduled
probe is not triggered again. After completion:

```text
python -B scripts/n9_recovery_check.py --verify-complete --run .runtime/n9_intracell_recovery --config plans/20260922_next_stage/RECOVERY_PROBE_CONFIG.json --snapshot reports/n9_intracell_recovery/PAUSED_SNAPSHOT.json --out reports/n9_intracell_recovery/ACCEPTANCE.json
```

Acceptance requires complete unique job membership, reverified record/trace integrity, unchanged
committed bytes, stable runtime and batch identity, consistent final gates, advancing cumulative time
inside the development cap, and a plausible comparison with summed cell time. It establishes
scheduled batch-boundary recovery, not arbitrary power loss or mid-write crash recovery.

The validator's output does not grant formal freeze/launch permission. Update the current readiness
from the real result and retain all prior evidence unchanged.
