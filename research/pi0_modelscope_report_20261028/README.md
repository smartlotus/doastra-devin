# Pi0 original formal-run evidence collector

This is an offline, read-only collector for the original scientific004 design.
It writes a new output directory containing `episodes.csv`, `REPORT.json` and
`REPORT.md`, capped at 200 KiB total with at least 3 GiB disk free after writing.
No actual AMD experiment or provider retrieval was performed for this delivery.
All test results are synthetic software fixtures, not scientific observations.

## Exact input binding

Run `python -B collect.py --request REQUEST.json --output NEW_DIRECTORY`.
Add `--scientific` to invoke the original scientific analyzer after evidence checks.
Never point the output at an existing run or source directory. Existing output
directories are refused. Inputs are never deleted or modified.

Request shape (all uppercase values are placeholders, not usable evidence):

```json
{
  "formal_run": "ABSOLUTE_EXACT_SCIENCE_RUN_DIRECTORY",
  "contract_path": "ABSOLUTE_PROJECT/plans/pi0_min_train_20261021/SCIENCE_NEXT_004.json",
  "contract_sha256": "822d0732d1b0a94cd4351cc9e8ec3119df6f1e9908ea5bfded6782d9997eb648",
  "identity": {
    "scientific_contract_sha256": "SAME_CONTRACT_SHA",
    "data_manifest_sha256": "FROZEN_HASH",
    "stats_sha256": "FROZEN_HASH",
    "base_sha256": "FROZEN_HASH",
    "source_sha256": "FROZEN_HASH",
    "recipe_sha256": "FROZEN_HASH",
    "tokenizer_sha256": "FROZEN_HASH",
    "config_sha256": "FROZEN_HASH"
  },
  "roots": [2036306000,2036306001,2036306002,2036306003,2036306004,2036306005],
  "max_input_bytes": 1,
  "analysis_path": "ABSOLUTE_PROJECT/research/pi0_min_train_20261021/platform_v1/analysis.py",
  "hardware_label": "ACTUAL_MEASURED_HARDWARE_IDENTITY",
  "observations": {},
  "training": null
}
```

Replace the one-byte read cap with the explicit approved total bytes to read,
including any full checkpoint. Hashes are lowercase SHA-256. The sole controller
must obtain `identity` from the frozen run binding; this collector does not prove
the authenticity of a caller-provided binding. Contract SHA, original six roots,
Base hash and recipe digest are checked against the original contract. All eight
original identity keys are required. This does not turn the historical proposal's
authorization field into permission to run; authorization remains with the root.

The collector examines only the 24 deterministic original directories:
`<endpoint>/<root>_<condition>/RESULT.json`, `CLOSED.json` and `EVENTS.jsonl`.
Endpoints are `official_Base_common_stats` and `adapted_final250_common_stats`;
conditions are `home` and `target_x_p030`. There is no recursive discovery or
credential export. Relative evidence paths cannot escape the explicit run and
credential-like paths, links and Windows reparse points are rejected. Source
writers must be quiescent or externally coordinated; this is not an OS sandbox
against malicious concurrent replacement.

## Evidence semantics

- An absent registered unit directory is explicitly NOT_RUN, reflecting the
  original caller creating that directory before executing a unit.
- An existing unit without both RESULT and CLOSED is EVIDENCE_INCOMPLETE with
  native status null. An OPENED marker or unclosed result alone proves neither
  current liveness nor successful completion. Scientific analysis is withheld.
- Closed results require full RESULT hash equality to CLOSED, equal status,
  complete expected endpoint identity, original root and condition, consistent
  success boolean and no pending native transaction for valid/invalid outcomes.
  Qualification rows cannot become formal episodes. INVALID, UNKNOWN and valid
  failures remain distinct. CLOSED UNKNOWN from a pre-episode exception may lack
  root/condition in the original writer; the exact unit path and endpoint identity
  are preserved, and it cannot advance phase acceptance.
- Raw traces are hashed and referenced, never copied into the report. Missing
  traces are explicitly recorded. This collector does not replace the original
  phase/provider proof acceptance. It never relabels an incomplete episode a
  technical failure or authorizes replay.

For a still-open unit, `observations` may map its exact unit directory to
`{"path":"observations/UNIT.json","sha256":"HASH"}`. This is an **external
controller observation**, not a new status written by this tool. The observation
must contain:

```json
{
  "schema": "pi0.controller.process_observation.v1",
  "identity": {"ALL_ORIGINAL_IDENTITY_KEYS":"VALUES", "endpoint":"EXACT_ENDPOINT"},
  "unit_directory": "EXACT_ENDPOINT/ROOT_CONDITION",
  "observed_epoch": 0,
  "state": "RUNNING",
  "process_alive": true,
  "authority": {
    "kind": "PROVIDER_PROCESS_OBSERVATION",
    "instance_id": "ACTUAL_INSTANCE",
    "process_id": "ACTUAL_PID",
    "process_start_id": "ACTUAL_CREATION_IDENTITY",
    "source_ref": {"path":"observations/provider_receipt.json","sha256":"HASH"}
  }
}
```

The observation and its nonempty underlying provider/process receipt are hashed,
and the observation must be no older than 120 seconds and not in the future.
RUNNING requires `process_alive=true`; UNKNOWN requires
`state=TERMINAL_INCOMPLETE` and `process_alive=false`. A stale or mismatched
observation is refused. The root controller must establish actual authority and
truth of the process observation; arbitrary user-generated JSON is not provider
proof. Offline collection cannot independently query liveness. If no such
observation exists, leave the map empty and retain EVIDENCE_INCOMPLETE.

## Training evidence

Optional `training` explicitly names three evidence references, each with relative
`path` and expected `sha256`: `result`, `checkpoint_receipt` and `checkpoint`.
The collector streams the entire checkpoint for size/hash verification without
unpickling or importing Torch. It checks original REAL_PI0_COMMON96 identity,
COMMITTED receipt, object/directory, result-to-receipt filename, equal step and
provider-tier/size/hash consistency. The old VM absolute checkpoint receipt path
is treated as provenance, while explicit relocated hashes bind current reads.

`complete250_receipt_verified` requires TRAINING250_DURABLE, step250 and lineage
updates250. This is an **offline receipt/byte check**, not checkpoint state-schema
validation, proof that the training actually occurred, or live provider readback.
A fixture checkpoint can test those checks without being loadable; tests explicitly
do that and make no model claim. No training input means NOT_SUPPLIED, not a
claim that training did not run. To collect an original FAILED.json or result
without a checkpoint, supply its result reference and set both checkpoint fields
to null. The collector preserves original status, recorded completed step, phase
and error type, with checkpoint acceptance false. It does not manufacture a
completion receipt or reinterpret an in-flight failure as a completed update.

## Scientific estimates and hardware

`--scientific` imports only the original `platform_v1/analysis.py`, pinned to
SHA-256 `f5b48fdbf6be1a99a38ef128d420ffd3cf66dd81d9d8f2f48d6329408ca28ecd`.
NumPy is required by that original module only at opt-in runtime. Missing NumPy
produces UNAVAILABLE_NUMPY_NOT_INSTALLED without installing anything. The collector
does not implement a second estimator. Incomplete local evidence withholds the
analysis. All 24 NOT_RUN records yield NOT_RUN_NO_OBSERVED_EPISODES rather than
an invented 0% success claim. The original analyzer controls incomplete-design
bounds, paired effects, bootstrap description and development-signal semantics.

CSV carries every episode identity/disposition and result/close/trace paths and
hashes. JSON retains the full frozen identity and all 24 records. Counts distinguish
VALID_SUCCESS, VALID_FAILURE, INVALID, UNKNOWN, NOT_RUN, RUNNING and incomplete
local evidence. Observed latency mean/count are descriptive within supplied
hardware only; a speed difference does not establish better task completion.
Paper eligibility is always NOT_ESTABLISHED_BY_COLLECTOR: engineering evidence,
full scientific execution, original provider acceptance, independent confirmation
and publication readiness remain separate claims.

CSV also includes `registered_inference_seed=root+1000000+7101` for every
registered unit, explicitly a planned seed rather than an observed value.
`observed_inference_seed` is populated only when the original RESULT records it,
and a disagreement is refused. `endpoint_weight_sha256` is the registered official
Base identity, or the adapted full-checkpoint SHA only when the supplied fixed250
checkpoint bytes and receipt were verified; adapted identity otherwise stays
blank. `weight_identity_basis` explicitly says that these identities do not prove
the endpoint loaded those weights. The AMD source hash can bind both original
package and separate AMD execution binding; the exact eight-key identity supplied
by the frozen controller is retained, without modifying the scientific contract.

Original RESULT supplies `termination_reason`, `controls_completed`,
`physics_completed` and `initial_fingerprint`. `recorded_wall_duration_seconds`
is CLOSED epoch minus OPENED epoch only when both exist and OPENED has the exact
unit identity. OPENED is read and hash-referenced. Negative/nonfinite durations,
bad identities, negative counters and malformed initial fingerprints are refused.
Missing timestamps remain null; filesystem modification times are never used.
NOT_RUN leaves observed seed, reason, counters, fingerprint and duration null.

## Actual checks and handoff

`python -B -m unittest -v test_collect`: **14 PASS**, 1.593 seconds, 2026-10-28.
In-memory `compile()` of both Python sources also passed, with no bytecode files.
All fixture writes were inside this directory and cleaned. Tests exercised full24
missing mapping, native CLOSED/hash/identity checks, trace refs, status/qualification
semantics, authoritative-observation freshness, training receipt/checkpoint hashes,
read budgets, exclusive outputs, disk floor and missing-NumPy handling. The NumPy
unavailability path used an import mock; actual scientific evaluation and provider
liveness were not tested. No GPU, network, installs, Git, shared state or original
source edits were performed. The project skill and required references were read
earlier in this same context; additional original sources read for this task were
native/durable, proofs, phase, training state/engine, contract and analysis code.
Root owns independent review, integration, packaging and checkpoint backup.
