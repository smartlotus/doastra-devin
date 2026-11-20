# AB-A A02 interface design (CPU-only)

This is an implementation design for qualification fixtures. It is deliberately independent of the old execution modules and has no model, simulator, provider, or control side effect.

## Components

- `research/ab_a/interface.py`: immutable observation and plan records, served-lane alignment, and deployment-visible gate features. Truth fields are kept in a separate label record and cannot be passed to the gate feature constructor.
- `research/ab_a/bank.py`: plan storage and resolution. It rejects future lanes, expired plans, duplicate plan IDs, and a request to repeat the last expired action.
- `research/ab_a/gate.py`: a two-action adoption rule interface. The CPU starter exposes fixed decisions only; it is not a learned gate and cannot produce a scientific result.
- `research/ab_a/ledger.py`: explicit counters for query, control, adoption, forced, invalid, timeout, and stop events. Counters are append-only within a fixture and do not infer success.
- `research/ab_a/proposals.py`: copies the two RGB views and five joint readings at their physical control indices, validates the two-frame window, and records native output before creating an aligned six-control plan. Diffusion uses raw lanes 1 through 6. FTE uses its six served lanes directly. The recorded observation digest covers raw RGB, joints, and indices. The processed-input digest still belongs to the model adapter.

## Qualification invariants

1. A plan queried at `s` serves lane `k=t-s` at control `t`; `available_at` must be respected.
2. A plan is not legal after its last served lane. The runtime must stop or acquire a new legal plan; it must not repeat the final action.
3. A new plan arriving while an old plan is legal is a choice between `continue` and `replace`; a new plan is forced only when no legal old plan exists.
4. Querying a shadow plan must not change the selected physical action or the environment/policy RNG counters.
5. Deployment gate features contain only encoded observation/proprioception/history/alignment metadata. Outcome truth is a separate label object and is never serialised into gate features.
6. A fixture can be repeated from the same saved state with the same inputs and reports exact equality where the underlying runtime promises determinism; otherwise it records a bounded tolerance and cannot be used for causal fork training.

## Exit conditions

Nine synthetic interface tests pass. [The local input receipt](../../reports/ab_a/A02/LOCAL_PUSHT_INPUTS.json) verifies 38 scene, environment source, and dataset metadata files. The environment entry point and scene XML also match the F2 and F3 pins. The [offline runtime probe](../../reports/ab_a/A02/RUNTIME_PROBE_001.json) imports the local CPU stack and verifies exact synthetic G05 processor parity. A02 qualification still requires A01 admission, a bound environment and resource owner, and a real bounded test of rendering, model inputs, shadow isolation, and restoration. A failed invariant returns `CODE_NOT_QUALIFIED` and keeps A03 closed.
