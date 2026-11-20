# MX010 per-case persistence adapter

This is a bounded implementation for the actual MX009 evidence-loss failure: the
old runner published a trajectory and result but lost its original raw journal
and full archive. The adapter does not reconstruct those missing records.

The admitted successor worker can replace its import of
`research.mx_kaggle_20261026.private_exchange001.launch010_suffix001.runtime.execute`
with `research.mx_suffix010_continuation_20261027.persistence.execute`.
The signature is identical. Supply the same verified archived source, assessment,
new frozen proposal, root, contract, evaluation directory, training directory,
existing job publisher, storage guard and renewable boundary. Do not call this
entry without the original supervisor and runtime admission.

At each ordered suffix result, the adapter creates a write-once capsule containing
all current public evaluation evidence, including fresh raw ledger/transactions,
OPENED markers, inherited derived baseline, six original prefix cases, run
identity, and STOP if present. It verifies every archived member against its
pre-snapshot hash and rechecks source bytes. It then uses the original publisher
for the RESULT and capsule and requires its full-byte SHA256 readback tier. Only
after both returns does it create a COMMITTED receipt and allow the original
runner to reach renewal/the next case. Failure propagates into the runner's
existing STORAGE_UNKNOWN path. Partial capsules and OPENED markers remain;
duplicate construction/case publication fails rather than replaying.

The wrapper is a consumer of existing runtime controls, not another state owner
or supervisor. STOP does not interrupt evidence preservation; the original runner
checks it before the next case and renewal. It does not claim arbitrary-step
resume. An interrupted suffix remains closed pending reconciliation. Capsule
commit is transport evidence, not acceptance of UNKNOWN scientific results.

The existing storage guard must reserve the uncompressed capsule plus tar header
overhead. Capsules are cumulative snapshots and are retained, so the prospective
disk/runtime budget must include up to 18 capsules and two additional evidence
operations per result (local seal and capsule provider put/readback). No caps are
expanded by this module. Full terminal archive, training checkpoints, exact owner
exit/release and access renewal remain the existing supervisor's responsibility.

Validation: `python -B reports/mx_suffix010_continuation_20261027/verify.py`.
Seven CPU tests include the real original Ledger with a new pending reservation,
STOP preservation, bad readback, source mutation, capacity refusal, ordered
publication and replay refusal. Test transport is explicitly a fixture. No
native/model/provider operation or experimental run was performed.

Root integration review additionally requires a nonempty provider file_id and exact integer byte count; receipts with missing identity or incorrect length cannot advance. These fields match the original archived MX_DRIVE_TRANSPORT Store receipt schema. The new counterexamples passed; no provider call was made.
