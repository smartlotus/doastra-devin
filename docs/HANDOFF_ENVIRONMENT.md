# Handoff environment and data reality

Recorded 2026-09-28 by the delivery agent. **Every number below was measured on this machine in
this session**, and the command that produced it is printed with it. Where a clone cannot reproduce
something, that is stated rather than smoothed over. This document authorises no launch, freeze,
resume or rollout.

Companion record for identity/provenance limits: [PROVENANCE_LIMITS.md](PROVENANCE_LIMITS.md).

## 1. What a fresh clone does give you

| Item | Measured value | How to re-measure |
|---|---|---|
| Tracked content | 78,912 files / 3.06 GB at `HEAD` (`e75b860a6`; the branch moved while this was being written) | `git ls-tree -r -l HEAD \| awk '$2=="blob"{s+=$4;c++} END{print c, s/1073741824" GB"}'` |
| Source | 272 tracked `.py`: `src/spatial` (19), `scripts` (67), `research/generalization`, `tests` (41 test files) | `git ls-files \| grep -c '\.py$'` |
| Expert/student episodes | **36,514 `.npz` = 2.46 GB inside git** | `git ls-tree -r -l HEAD \| awk '$5~/\.npz$/{c++;s+=$4} END{print c, s/1073741824" GB"}'` |
| Run evidence | 75,332 committed files under `runs/` (manifests, receipts, gates), 37 report dirs | `git ls-files runs \| wc -l` |

**The training data is reconstructible from git.** `data/` is gitignored, but it is only a generated
cache. `src/spatial/student_data.py:49 _cache()` rebuilds `data/student_cache/<key>` from the
committed `.npz`, gated by sha256 in both directions. Verified read-only here:

* `runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json` → 243 episode rows; spot-check
  of 5 rows: `sha256(source .npz) == row["sha256"]` for **5/5**.
* `runs/l1_visual_shift_v3_prepare_20260928/bundle24.json` → **29/29** catalog IDs are members of that
  committed dataset; **29/29** referenced `student_cache` directories exist and **all 116** `.npy`
  files inside them match their `cache.json` hashes.

There is no `--verify-stats` CLI flag in this project; the read-only gate is the function itself,
executed here against the committed bundle with the production interpreter:

```
$env:PYTHONPATH="src"
& "C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe" -B -c "from research.generalization import scoped_stats; import json; print(json.dumps(scoped_stats.verify_scoped_bundle('runs/l1_visual_shift_v3_prepare_20260928/bundle24.json'), indent=1))"
```

Observed output: the refit matches the claim with `observations = 2188` and
`claimed_observations = 2188`; `observation.images.cam_top` / `cam_side` are reported as
`fixed_constants: true` — *"fixed declared constants, not fitted"* — and `bundle_contract` is
`fe68c6bd…`. `verify_scoped_bundle` writes nothing, so it is safe to run while a campaign is live.
`scripts/l1_visual_shift_v3_prepare.py:52` is the production caller.

## 2. What a fresh clone does NOT give you

1. **Any Python environment.** `scripts/run.ps1:35` and `operations/l1_visual_shift_v3/entry.ps1:8`
   hardcode `C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe`, and
   `run.ps1:36` throws `Missing read-only runtime` when it is absent. The repo carries **no** root
   `requirements.txt` / `pyproject.toml` / lock file; the only two requirement files are
   `extensions/manipulation_lab/requirements.txt` (different subproject) and
   `webhelp/r5/requirements.txt` (`numpy==2.3.5`, `scipy==1.17.0` — a web-review artifact, not this
   runtime). **14** committed `.py` files carry a `lerobot` import (31 mention the name), and no
   version is recorded for it anywhere in git.
2. **All checkpoints.** `git ls-files | grep -c "/checkpoints/"` = **0**; no `.safetensors`, `.pth`
   or `.bin` is tracked (`.gitignore:9 runs/**/checkpoints/`). On disk: **74.4 GB** in 61 checkpoint
   trees — 153 `model.safetensors` (59.8 GB) + 51 `training_state.pt` (14.6 GB), **191 files over the
   100 MiB GitHub per-file limit**, largest single file **1,017 MB**. Consequence: a clone can read
   every reported score but cannot recompute one, cannot inspect a policy weight, and cannot continue
   any eval cell.
3. **The simulator and the policy library**, both outside the repo: `scripts/l1_visual_shift_admission.py:24`
   → `C:/Users/28389/Desktop/lerobot/so101-workspace/work/pushT-so100/src/env_gym_ee.py` (8,993 bytes,
   sha256 `142a110df4dc6f30428bbe696123ead5…`), and `src/spatial/core.py:11` →
   `SOURCE = Path("C:/Users/28389/Desktop/lerobot/so101-workspace")`.
4. **Hardware facts.** `scripts/l1_visual_shift_v3_operations.py:12` fails closed on GPU ownership;
   nothing in git records the GPU class or memory.
5. **The newest state on the default branch.** `origin/main` = `a6dc2e1f6`; the L1 line is **88 commits
   ahead of it** and `git cat-file -e origin/main:scripts/l1_visual_shift_v3_prepare.py` fails, so
   `main` does not contain the V3 work at all. L1 lives only on
   `codex/manipulation-sampling-execution`.

Deliberately local, by user decision on 2026-09-28: `runs/n9_spatial_response_5703c375964a/eval9_*`
(495.5 MB / 16,148 files of per-episode traces) and the then-live
`runs/l1_visual_shift_bba838ac665e` (198 MB / 5,021 files). Also never committed: the 51 GB
`lerobot_old_copy_not_importable/` read-only copy (now root-anchored in `.gitignore`).

## 3. Measured runtime to reproduce

Produced by `& "C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe" -c "import sys,torch,lerobot,numpy,scipy,pytest;print(...)"`:

| Component | Value |
|---|---|
| Interpreter | Python **3.10.20** at the path above |
| torch | **2.10.0+cu128**, `torch.version.cuda` = 12.8, `cuda.is_available()` = True |
| lerobot | **0.4.4**, non-editable, `...\envs\so101\lib\site-packages\lerobot\__init__.py` |
| numpy / scipy / pytest | 2.2.6 / 1.15.3 / 9.1.1 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, **8.0 GB**, compute capability **(12, 0)**, driver 592.82 |
| so101-workspace revision | git `6e38cf71fcb39525ac14c8e276903c567a356ad3` (2026-09-18, 1 dirty path) |

`nvidia-smi` is **not on the Git Bash PATH** here; query the device through `torch.cuda` instead.
Note a second interpreter exists on this box — global `python` 3.11.5 with `torch 2.10.0+**cpu**`.
It is not the production runtime; do not report its numbers as the campaign's.

`run.ps1` builds the rest of the runtime context deterministically, so use it rather than calling the
interpreter ad hoc: it redirects 12 cache roots (HF, torch, matplotlib, TEMP/TMP, CUDA, Numba) into
`.runtime/`, sets `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, `PYTHONUTF8=1`, `PYTHONPATH=src`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8` and `HF_HUB_OFFLINE=1` / `HF_DATASETS_OFFLINE=1`, and **refuses to
run through a reparse point** (junction/symlink) in any of those directories.

## 4. Path dependency (the quiet one)

`_cache()` resolves episode rows through `inside(ROOT, row["path"])`, and the committed records store
**absolute** Windows paths (`C:\Users\28389\Desktop\doastraforgpt\runs\...`). **17 of 272** tracked
`.py` files embed that absolute root (e.g. `papers/20260917_complete_student_study/verify_final.py:3`,
`reports/final_review_20260917/analyze_snapshot.py:8`). So the data chain closes only when the clone
lives at exactly `C:\Users\28389\Desktop\doastraforgpt` (or the records are rewritten, which would
change hashes and therefore identities — see PROVENANCE_LIMITS.md).

## 5. Verification block actually run for this document

```
git ls-tree -r -l HEAD | awk '$5~/\.npz$/{c++;s+=$4} END{print c, s}'   # 36514 npz, 2.46 GB
git ls-files | grep -c '/checkpoints/'                                   # 0
find runs -path '*/checkpoints/*' -type f -printf '%s\n' | awk '{s+=$1;n++;if($1>104857600)b++}END{print n,s,b}'
git -C "C:/Users/28389/Desktop/lerobot/so101-workspace" rev-parse HEAD    # 6e38cf71fcb39...
& "...\envs\so101\python.exe" -c "import torch,lerobot;print(torch.__version__, lerobot.__version__)"
$env:PYTHONPATH="src"; & "...\envs\so101\python.exe" -B -m pytest tests/test_visual_shift_contract_v3.py -q -p no:cacheprovider
```

Last line measured: **29 passed in 8.09 s** under the production interpreter (3.10.20 / cu128). The
same file under the global CPU interpreter gave 29 passed in 17.46 s; both are reported so nobody has
to guess which runtime a claim came from.

## 6. Bottom line for a taking-over engineer

Understand the project from the repo: **yes** — code, 41 test files, configs, manifests, receipts,
audits and the planning spine are all committed, and the episode data needed to re-derive the training
sets is committed too. Re-execute the current campaigns from the repo: **no** — stop conditions are
(1) unpinned external interpreter/lerobot/PushT, (2) zero checkpoints, (3) GPU/ownership, and (4) run
identities that are byte-form sensitive (see PROVENANCE_LIMITS.md). Read
[AGENT_WORKFLOW.md](AGENT_WORKFLOW.md) and [plans/LATEST.md](../plans/LATEST.md) next; the newest
state is on `codex/manipulation-sampling-execution`, not `main`.
