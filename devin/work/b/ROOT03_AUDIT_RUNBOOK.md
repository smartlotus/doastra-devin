# root_03 INDEPENDENT_AUDIT drop-in runbook

Purpose: the single command that validates root_03's independent audit the
moment it lands, and what PASS unlocks.

## Where the audit must land

`devin/evidence/b_runtime/root_03/INDEPENDENT_AUDIT.json` — inside the
existing root_03 directory, beside `CONTRACT_PROVENANCE.json`,
`STAGE_VERIFIED.json`, `WORKER_OPENED.json`, and `guard/`. Same schema as
the packaged root_01_transport_02 / root_02 audits (output of
`audit_conditional_pilot.py 3`).

## The one command

```bash
PY=$(uv python find 3.11)
$PY devin/work/b/audit_ledger.py --gate devin/evidence/b_runtime/root_03
```

Exit 0 → PASS. Then regenerate the consolidated ledger:

```bash
$PY devin/work/b/audit_ledger.py --write devin/work/b/AUDIT_LEDGER.json
$PY devin/work/b/check_roster_binding.py
$PY devin/work/b/test_comparator.py
```

`validate_root_audit.py devin/evidence/b_runtime/root_03` gives the
fine-grained breakdown (rows, budgets, count reconciliation, trace and
initial-observation identities, archive/receipt identity, release fields,
paid-lease/active caps, and cross-check against the vendored
`ROOT_03_CLOSEOUT_OBSERVATION.json`).

## What PASS unlocks

- root_03 gate verdict moves from `PENDING-AUDIT` to `PASS` at OBSERVATION
  level (or FULL_RECEIPTS if the acceptance/closeout receipts are also
  vendored).
- `AUDIT_LEDGER.json` cumulative denominator: 16 audited + 8 pending +
  40 unopened → **24 audited + 40 unopened = 64 cells**.
- The seven row-level `not_verifiable_at_observation_level` items in
  `root03_observation_check.json` are resolved by the audit's row-level
  assertions.

## Failure modes

- Exit 2 DISCREPANCY → see `discrepancies` list; each entry names the
  failed check and the observed-vs-expected values.
- Exit 3 INVALID_INPUT → file unreadable or missing required fields; not
  an audit verdict.
