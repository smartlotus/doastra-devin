# Pi0 5000-update revision (`pi0_modelscope_formal_20261031_5000`)

This is a **new revision** for the 5000-update dose successor in
`reports/pi0_modelscope_amd_20261028/contract_5000_20261031/`.  The frozen 250
modules are imported read-only and are not edited.  No training, provider call or
network request was made in this task; the code is prepared and unit-tested only.

## What is parameterized

| switch | behavior |
| --- | --- |
| `--updates N` | default `250` delegates to the frozen 250 module (`resolve_profile`); `5000` requires the three 5000 gate documents and pins `CONTRACT_5000.json` SHA-256 `b7dba5e5…`. Any other budget is refused. A 5000 request can never fall back to 250: the plan/preflight record carries `requested_updates`, `effective_updates`, `contract_updates` and the contract SHA, and `assert_not_downgraded()` is enforced. |
| `--checkpoint-schedule` | default `0,250,500,1000,2000,3000,4000,5000`; the contract forbids off-schedule saves, so any other list is refused (the 250 profile accepts only `0,125,250`). Labels are `step0000 … step5000`. |
| `--resume` | finds the latest committed v2 checkpoint (after `recover_incomplete()` finishes exact locally-serialized bytes or archives unprovable leftovers), restores parameters, AdamW optimizer, scheduler tuple, Python/NumPy/Torch/CUDA RNG and sampler RNG/exposure, then continues at `step+1`. It refuses a changed contract/data-binding/source-manifest/config/binding identity. A `PAUSED_DURABLE` permit is written at every safe pause; a kill recovery is recorded as `RECOVERED_LATEST_COMMITTED` with the writer lock as owner-exit proof. |

## State and logging

- `pi0.common96.fullstate.v2` checkpoint payload (torch, immutable generation,
  provider full-byte SHA-256 readback): trainable parameters/order,
  `optimizer.state_dict()`, the closed-form scheduler tuple, four RNG states,
  sampler state, `scaler=null`, full config/identity, `DATA_BINDING`/`CONTRACT_5000`/
  `SOURCE_MANIFEST` hashes, counts, full metric list and error ledger.
- `training/METRICS.jsonl`: one flushed/fsynced record per update with `update`,
  `train_loss`, `lr`, `grad_norm`, `throughput` (seconds and updates/s), `peak_mem`
  (allocated/reserved/max/RSS or `UNAVAILABLE`), `error_count`, and `sample`
  (`episode_id`, `root`, `condition`, `anchor`, `valid_lanes`).
- `training/CALLS.jsonl`: event ledger with `attempt` ids and epochs.
- At each schedule point an evaluation runs on the same 12 fixed episodes
  (2036306000–2036306005 × `home`/`target_x_p030`), with the frozen inference seed,
  paired initial fingerprints and the contract envelope.  Per-episode rows
  (`episode_id`, `success`, `status`, final/min dxy, final yaw, controls, queries,
  checkpoint/config/identity SHA-256) go to `eval_step<NNNN>/EVAL_ROWS.jsonl`.
- `TRAINING_LEDGER.json`, `CHECKPOINT_INDEX.json`, `OUTPUT_INDEX.json`
  (bytes + SHA-256, self excluded from its own index) and a `FINAL_RESULT.md`
  skeleton whose conclusion fields stay `TBD`.
- The contract prose cost model counts nine evaluations / 108 episodes, while its
  own schedule lists eight points / 96 episodes.  `schedule.evaluation_caps()`
  computes caps from the actual schedule and records both numbers rather than
  silently copying the prose.

## Engine identity

`engine_integrity.py` checks the training kernel against `SOURCE_MANIFEST.json` and
the pinned constants.  The recorded evidence is `ENGINE_UNCHANGED.json`:
`engine.py` is 5,045 B / `d83225afecffd778d87b2223ad65f697330ed15e1840ccb4a38be97814b82e3e`
and all nine tracked files are `UNCHANGED`.  `test_engine_hash_is_unchanged` fails if
any of them moves.  The new loop reuses the existing backend/data/sampler/alignment
modules; it only parameterizes the budget, schedule, v2 state and logging.  The
unmodified `Pi0Backend` still writes its frozen `scheduler_decay_steps=250` metadata
field; the LR actually assigned before every optimizer step is the 5000 closed-form
value from `schedule.py` (warmup 25, decay horizon 5000).  Editable backend math was
deliberately not touched to keep the byte hash.

## Layout expected by `run_5000.sh`

```
PKG_ROOT=/mnt/workspace/pi0_5000_root_20261031     # must contain this repo's code
  research/ plans/ reports/ ...                    # PROJECT_ROOT (default PKG_ROOT)
  base/model.safetensors                           # recorded 14,005,618,584 B Base
  base/config.json base/policy_*.json ASSET_REVISIONS.json TOKENIZER_FILES.json
  tokenizer/                                       # five PaliGemma files
  common96/manifest.json + episode arrays          # DATA_ROOT
  contract_5000_20261031/                          # staged gate docs, binding, preflight
  science_run/                                     # created by the worker
DATA_TAR=/mnt/workspace/pi0_dl/dataset.tar         # recorded 2,723,082,240 B common96 tar
DURABLE_ROOT=/mnt/workspace/pi0_durable_20261031
QUAL_DIR=/mnt/workspace/pi0_qual_cloud_001
AMD_BINDING=/mnt/workspace/AMD_NATIVE_BINDING.json
GRANT=/mnt/workspace/pi0_5000_grant.json           # owner-created, never by this script
```

For a fresh attempt also set `SESSION_ID`, `SESSION_START_EPOCH`,
`SESSION_START_SOURCE`, `DEADLINE_EPOCH`.  `run_5000.sh` stages/verifies the three
gate files, measures rocm-smi/disk/full-byte hashes read-only, builds a write-once v3
binding, runs admission preflight, launches the worker, then writes indexes and
`RUN_RECEIPT_<attempt>.json`.  Resume needs `BINDING_PATH` pointing at the opened
run's binding.  The preflight refuses an unmeasured lease budget unless
`ALLOW_UNVERIFIED_BUDGET=1`; `COSTS` may name a measured cost JSON.  Resume is
supported from a committed v2 checkpoint (including `step0000` after qualification);
a kill during qualification/Base12 before the first committed training state has no
resume point and needs a fresh run root, never a fabricated continuation.

## Addendum gates (2026-10-31)

`run_5000.sh` also stages and hash-pins
`reports/pi0_modelscope_amd_20261028/contract_addendum_20261031/`:

- `check_hardware.py` measures H0–H4 (one device, `gfx942`, ≥200 GB VRAM, real 4096² bf16 matmul,
  python/torch/HIP equality) before the measured preflight and writes `HW_PRECHECK_<attempt>.json`.
  Exit 2/3 stops the attempt; there is no float16/fp32/different-card fallback.
- `provider_guard.py permit` runs immediately before the launch. It verifies every committed
  checkpoint, treats orphan/pending/uncommitted checkpoints as `PERSISTENCE_UNKNOWN`, refuses a
  fresh launch over an opened or unresolved root (including an unresolved claim from another run
  root) and writes `LAUNCH_PERMIT_<attempt>.json` plus a claim under `$DURABLE_ROOT/LAUNCH_CLAIMS/`.

Both receipts are recorded in `RUN_RECEIPT_<attempt>.json` (`hardware_returncode`,
`launch_guard_returncode`, `hardware_precheck`, `launch_permit`). Its 42 offline tests are
`python -B reports/pi0_modelscope_amd_20261028/contract_addendum_20261031/test_addendum_20261031.py`.

The driver also freezes `science_run/PRECHECK.json` (plus a per-attempt copy) before training:
gate-document bytes, the measured record, the HW receipt, the admission preflight, the permit and
the binding. `reporting.write_all` emits `VALIDATION_CURVE.json`/`.csv` beside the ledger and
checkpoint index: one row per evaluated episode, a summary row for every scheduled point that has
no rows yet (`NOT_RUN` / `INCOMPLETE_RETAINED`), no imputed numbers, `selection_rule=FINAL_5000_ONLY`.
After the owner stops the instance, `release_receipt.py` writes `PROVIDER_RELEASE.json` (it refuses
a missing terminal receipt, an `unknown` status and anything that looks like a signed URL).

## Commands

```
python -B -m unittest research.pi0_modelscope_formal_20261031_5000.test_formal_revision_5000 -v
python -B -m research.pi0_modelscope_formal_20261031_5000 plan --updates 5000 \
  --contract reports/pi0_modelscope_amd_20261028/contract_5000_20261031/CONTRACT_5000.json \
  --data-binding reports/pi0_modelscope_amd_20261028/contract_5000_20261031/DATA_BINDING.json \
  --source-manifest reports/pi0_modelscope_amd_20261028/contract_5000_20261031/SOURCE_MANIFEST.json \
  --root . --output /tmp/PLAN_5000.json
```

`plan`/`preflight` import no torch and start nothing.  The native evaluation path is
implemented but **not executed here** (no GPU/OSMesa/qualification on this box), and
the 5000 run itself has not been launched.
