# B1 successor010 preparation

This module prepares and audits the actual provider010 deployment without
provider access. The user's per-kernel cap remains **2400 seconds**. The old
whole-job interface reserves9900 seconds; its entry minimum is3250 seconds.
`run_vm.py` therefore only emits an immutable refusal and returns2. It has no
environment setup, credential, provider, model or `JOB_STARTED` path.

The actual local deployment and evidence are in
`reports/project_status_20261028/b1_launch010/`. Its large hardlinked input
tree is intentionally local and gitignored. The receipt preserves its accepted
source identity and current manifest hash.

`prepare inventory` verifies that deployment, current source closure and009
exposure. It produces public preparation evidence, **not** STAGING/JOB.
`prepare notebook` requires a root-assigned `owner/slug` and that inventory. It
creates private CPU/no-network metadata and an embedded refusal notebook. It
does not mint a slot, request a GPU or submit anything; there is no reason to
spend a real kernel merely to rediscover the known incompatibility.

`freeze` is a prepare-only builder for an **actually prepared LinuxCPython3.13
VM**. Its CLI requires the accepted packet/index, actual prospective
deployment/manifest,009 parent/registration/terminal, root-selected cumulative
cost evidence, public actual exchange config and fresh destination. It hashes
the actual running interpreter, verifies model/checkpoint/native/teacher/
historical/environment inputs, keeps the2GiB VM floor, constructs successor
scope and rebinds `matrix.execution_deployment` to the new manifest. It reseals
both matrix and JOB, then writes STAGING/JOB/REGISTRATION/PREPARE_RECEIPT. The
receipt still has `execution_admissible=false`; no job is started. The builder
does not read `private/access.json`. Real entry/T1 qualification remains separate.

Command entrypoints (from the project root):

```text
python -B -m research.b1_remaining_kaggle_20261025.paired_evaluation001.launch010.prepare --help
python -B -m research.b1_remaining_kaggle_20261025.paired_evaluation001.launch010.freeze --help
python -B -m research.b1_remaining_kaggle_20261025.paired_evaluation001.launch010.run_vm --result <fresh-refusal.json>
python -B -m unittest research.b1_remaining_kaggle_20261025.paired_evaluation001.launch010.test_launch -v
```

The final command uses only CPU fixtures in this directory. The separate
`audit_local` CLI verifies real deployment/model bindings and actual009
successor reconciliation, using an explicitly labelled CPU staging stub; it
writes only an audit receipt and never an executable JOB or fabricated VM path.

The scoped report explains the versioned interface needed for smaller phases.
Do not launch `job_prepare004.entry_block`, replay009 UNKNOWN, reuse009's local
80 queries as provider evidence, enlarge the cap or change frozen sources.
