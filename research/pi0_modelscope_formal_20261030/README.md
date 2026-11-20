# Pi0 formal revision: ModelScope NAS durable provider (`pi0_modelscope_formal_20261030`)

The AMD instance now holds a passed Pi0 qualification (`AMD_PI0_QUALIFICATION_PASS_NOT_FORMAL`,
11 real optimizer returns, cross-process restore reproduced at rtol 1e-5 / atol 1e-6) and a passed
native49 replay. What still blocked the formal line was not compute - it was the durable provider.
The pinned formal package admits exactly one provider class, `research/pi0_min_train_20261021/storage.py`,
which binds a Google Drive folder, and Drive is unreachable from a ModelScope instance
(`[Errno 101] Network is unreachable`, measured 2026-10-30).

This directory is a **revision**, not an edit: the pinned `pi0_modelscope_formal_20261028` files are
bound by the qualification run's `sources` inventory, so changing them in place would invalidate the
qualification that was just earned. Nothing here touches the scientific budget - 250 updates,
effective batch 1 (microbatch 1 x accumulation 1), BF16, seed 7101, 24 registered episodes stay frozen.

## What actually changed

| clause | pinned line | this revision |
| --- | --- | --- |
| required package assets | `PUBLIC_STORAGE.json`, `drive_transport.py` | `MODELSCOPE_STORAGE.json`, `durable_store.py` |
| transport | Drive folder, unreachable | the instance NAS mount `/mnt/workspace/...` |
| provider observation | root's authenticated Drive observation | a real mount round-trip (`NAS_PROBE.json`) |
| cloud execution | contract `cloud_execution_authorized=false` | a separate owner grant record; contract bytes and their SHA untouched |
| session clock | `.private/access.json` Drive credential expiry | `session_expires_at_epoch` of the actual DSW allocation |

Everything else in `validate()` is the same check against the same pinned constants
(`822d0732...` contract, `6f604e5b...` lock, `b20b551e...` manifest, `0745c569...` statistics),
reusing the pinned helpers `read`, `sha`, `local`, `check_qualification` and `Boundary`.

## Why the NAS is a provider and not a downgrade

`commit()` keeps every property the checkpoint tier assertions actually depend on
(`science_train_v1/state.py:81-97`): one generation per content digest, private dot-paths refused,
a receipt whose `tier`, `sha256` and `bytes` must all agree, and a readback opened from the
provider through a **separate handle** rather than the buffer that was uploaded. `durable_store.Store`
streams in 8 MiB chunks and resumes by offset from a journal, so a 2.44 GB state never has to fit in
memory. Durability is measured, not assumed: this mount survived a full instance replacement on
2026-10-29 with the weights, the data tar, both git repositories and the 16 torch shards intact.

It publishes nothing. The owner fenced hub uploads on 2026-10-29 to the exact 2.7 GB common96 tar
only - "never weights, code or other data" - so `ModelScopeStorage` refuses to run unless the
declaration says `hub_upload_of_weights_or_code: false`, and the grant record repeats it.

## Re-running the checks

```
python -B -m unittest research.pi0_modelscope_formal_20261030.test_formal_revision_r2   # 19 tests
```

The tests are negative controls first: an unprobed mount, a drifting staged store, a corrupted
provider object, a silent re-upload of a committed generation, four shapes of a missing owner grant,
and a session window shorter than the 1200 s closeout reserve.

## On the instance

```
python -B -m research.pi0_modelscope_formal_20261030.build_formal_r2 \
  --package /mnt/workspace/pi0_proj_r2 --project /mnt/workspace/pi0_proj_r2 \
  --contract plans/pi0_min_train_20261021/SCIENCE_NEXT_004.json \
  --qualification /mnt/workspace/pi0_qual_cloud_001 \
  --amd-binding <AMD_NATIVE_BINDING.json> --grant <OWNER_FORMAL_GRANT_20261030_001.json> \
  --data-root <relative data dir> --session-id dsw-<gateway> \
  --session-start-epoch <real allocation epoch> --session-start-source "ModelScope console" \
  --deadline-epoch <real reclaim epoch> --reserve 1200 --output FORMAL_BINDING_R2.json

python -B -m research.pi0_modelscope_formal_20261030 preflight --root <pkg> --binding FORMAL_BINDING_R2.json \
  --contract <contract> --output PREFLIGHT.json          # admits, runs nothing
python -B -m research.pi0_modelscope_formal_20261030 run --root <pkg> --binding FORMAL_BINDING_R2.json \
  --contract <contract>                                   # the actual formal attempt
```

`preflight` calls the full `validate()` - contract, lock, qualification receipts, native binding,
source inventories, session clock - and stops before any model import. Use it before spending a
fresh two-hour allocation window, because a rejected admission should cost seconds, not a window.

## Still not done here

`validate()` has never been executed against real package bytes; it has only been unit-tested on
staged fixtures, because the DSW gateway session expired (an Aliyun login with a slider CAPTCHA is
the owner's step) and the current allocation's recorded worker-launch bound had already passed.
`adapter_r2.execute` is likewise unbuilt-until-run: the formal 250 has produced 0 updates so far.
