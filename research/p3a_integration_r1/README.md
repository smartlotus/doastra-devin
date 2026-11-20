# P3A audit repair R1

Versioned implementation for `webhelp/02_CODE_AUDIT.md`. Frozen source files and historical runs remain unchanged.

The production collection, training and evaluation writers use one incremental inventory. SQLite transactions keep durable precharges and incremental summaries. Saved audits recompute all 22 counters without writing state. A supervisor publishes completion only after the child exits and releases its owner/resource lease.

Entry: `python -B -m research.p3a_integration_r1.entry ACTION --contract PATH --run PATH`. Both paths are mandatory. Actions include `start`, `resume`, `status`, `check`, `stop`, and read-only `monitor`. Only a new `p3a-integration-r1` contract is accepted; old campaign contracts and terminal runs are rejected. Resume requires clean PAUSED, matching source/contract identity, cumulative budget, native transactions and checkpoint cursor.

The explicit CPU fixture runs the production collection/audit graph with two synthetic roots. It never establishes native or learned-model acceptance. Scientific contracts select the actual World and require qualification evidence plus the `matched_support_new_root` scope. No new scientific contract or dataset is supplied here.

The CLI supervisor currently waits in the invoking host. Detached Windows dispatch and formal BAT integration have not been accepted for R1. The existing shared dispatcher and old BATs have not been changed.

Verification and exact adoption limits: [repair report](../../reports/20261020_code_audit_repair_r1/RESULT_REPORT.md). Regression command: `python -B -m unittest discover -s tests -p test_code_audit_repair_r1.py -v`, with the project root and `src` on PYTHONPATH.
