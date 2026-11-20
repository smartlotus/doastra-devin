# Prospective formal ACT execution source

This is the new four-model source package prepared by chat
`01a1697a-601b-7c50-bc59-0cda4d940adf`. No GPU has been allocated by this package.
The frozen workload is 24_7101, 96_7101, 24_7102, 96_7102, each at fixed5000,
followed by the existing 384 paired episodes clustered over 48 roots.

The package binds the admitted DATA192 manifest without changing its data,
statistics, episode order or asset identities. It binds the verified 4.53 GB ACT
wheelhouse, complete 316-file LeRobot source inventory, pinned ResNet18 asset
and the original `pusht_formal_act_20261022` output interface. The native neural
evaluation caller remains unqualified. `vendor_act.py` and `dataset_adapter.py`
are unchanged from the current pool source.

Implemented paths:

- Canonical model identity shared by original capsule/RUN/TERMINAL/export.
- Exclusive atomic local checkpoint publication after full tensor verification.
- Synchronous archive publication through the existing Drive Store. An update
  cannot continue past a failed provider save. All provider generations remain.
- Fresh provider-byte recovery, including when the old local capsule is missing.
- Explicit GET-only reconciliation of the original uncertain upload ID and
  immutable archive, with no second write. Use `portable_unit.reconcile` only
  after the actual owner exits. Formal reconciliation yields PAUSED; interrupted
  qualification is preserved and does not automatically replay.
- Two-process qualification of two reference updates plus one replay update,
  with a real step-zero capsule. These three calls are engineering work.
- Fixed5000 exporter preserving original capsule and receipt bytes. The archive
  and capsule hashes remain separate. MX's old bare-capsule reader still needs
  an explicit compatible input binding.
- Existing credential exchange at complete optimizer/object boundaries, with
  cross-process sequence validation. An exchange already in progress drains
  under its original timeout after STOP; new compute is refused, saves can finish.
- Cold cloud orchestration restores the pinned environment/data/backbone,
  runs the two qualification processes, then the four model processes in order.
  Child exit and provider durability are separate release requirements.
- Host adapter reuses the exact actually executed DATA192 readback V2 lifecycle,
  retained Windows guard and confirmed source transfer. It defers release if a
  training child or provider outcome is unknown. No replacement VM is requested.

Local checks from the project root:

```text
python -B -m unittest discover -s research/pusht_formal_act_20261024/tests -v
python -B -m research.pusht_formal_act_20261024.cold_validate
```

The tests use small CPU tensors and a local provider fixture. They do not claim
CUDA qualification, cloud persistence, formal training or model learning.
`manifest.json` deliberately has `SOURCE_PREPARED_HOST_ADMISSION_REQUIRED`;
both qualification and training reject this status.

Next execution work: verify running-host takeover and fresh-VM pipeline resume,
prepare current credentials, freeze the actual launch packet,
and issue one exact ticket in the original public ledger. Then run the real cold
package, qualify recovery, and execute the registered models and evaluation.
Every committed provider generation is retained; local redundant caches keep
step0, the latest two generations and final5000. Offload requires the original
full-provider-readback receipt and preserves the original local receipt.
No artificial user CU/wall cap or invented VM deadline is used.

`plans/pusht_formal_act_20261024/HOST_BINDING_PREPARATION_001.json` and
`reports/pusht_formal_act_20261024/package002/PREPARED.json` are preparation
evidence, not admission. The former binds 192 source dependencies, the latter an
819,200-byte source TAR. New subagent reviews use medium reasoning as requested.

The 46,830,571-byte backbone is excluded from Git and is already staged locally.
Its immutable SHA is f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec.
Original model source: `.runtime/pusht_round2_20261020_v1/training_source/model_assets`.

Operator commands (exact admitted binding and ticket required):

```text
python -B -m research.pusht_formal_act_20261024.control status --binding <binding> --ticket <ticket>
python -B -m research.pusht_formal_act_20261024.control pause --binding <binding> --ticket <ticket>
python -B -m research.pusht_formal_act_20261024.recovery --binding <binding> --ticket <ticket> --sdk-credential <current-private-snapshot> --release
```

Pause requests the original guard's cooperative STOP and is not a claim that
cloud computation has stopped. Recovery requires both original local owners
proven gone, fetches existing closed results, and never dispatches training.
It uses the original UUID with refreshed proxy credentials, independent return
staging, exact child/boot/durability checks, and at most one original endpoint
release POST. Any prior lifecycle or recovery release request forces GET-only
inventory reconciliation. Active/unknown owners and uncertain evidence retain
the VM. Original run records and session store are preserved. Recovery with `--wait` now services the original worker's credential exchange
without starting another computation. It restores only exchanges whose remote
mailboxes match the original local intent. Ambiguous exchanges fail closed.
Fresh-VM pipeline resume is not yet integrated.
25 local tests pass; actual cloud takeover is not yet exercised. Preparation
binding002 supersedes binding001 for current source; neither is admission.

Running-host takeover: add `--wait` to the recovery command after both original
local owners are proven gone. It observes the same cloud job, forwards scoped
STOP, and exits on RETURN_ERROR or actual proxy expiry without releasing an
unproven task. Preparation binding004 binds 195 current source dependencies;
binding003 predates the RETURN_ERROR fix. 27 local tests pass.

Clean cross-VM continuation is now wired through resume_bundle.py. It requires
closed clean-pause evidence and confirmed release, keeps the original /content
base on the fresh VM, imports original metadata without STOP/OWNER, preserves
qualification, skips completed models and restores a paused model through the
existing provider checkpoint loader. A failed restore preserves prior committed
update lower bounds and remains UNKNOWN. Unknown/crashed original runs are not
automatically replayed. Each continuation requires its own binding/ticket and
unchanged frozen source packet. 32 local tests pass; this is not a cloud result.

package003 is frozen for the original 4 x 5000 scientific workload. HOST_BINDING_001
uses current SDK snapshot003; readiness is checked again at actual admission.
