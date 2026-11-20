# Source and environment map

The transfer tree is a development snapshot with independent Git history. [SOURCE_MAP.json](SOURCE_MAP.json) records exact historical Git source SHAs, scoped overlays and per-file source hashes. [BUNDLE_MANIFEST.json](BUNDLE_MANIFEST.json) records the actual packaged bytes, including evidence and portability additions. A locally installed skill or a working-tree source file has a captured SHA-256 and may only be recoverable from this transfer snapshot. Source hashes and the source repository SHA serve different purposes.

| Scope | Code and plans in this checkout | How to interpret the source |
|---|---|---|
| Shared PushT and ACT | `src/spatial`, `configs`, `scripts`, `operations`, `research/act_*`, `tests` | Historical ACT-final source with selected project working files. The Windows host scripts remain frozen historical references. |
| A and B | `research/ab_a`, `research/ab_a_next`, `research/ab_b`, paired tests and corresponding plans | Earlier required modules carried forward into the A-final and B-bottleneck scoped overlays. Current A/B status is maintained in the [handoff](../.ops/PROJECT.md). |
| Recovery and manuscripts | `plans/20261118_recovery_execution`, `papers` | November 18 recovery and paired component manuscripts use their own source refs. Selected older paper source and publication assets are retained. See the [evidence index](evidence/README.md). |
| Cloud control and dependencies | `scripts/colab_cli_20261020`, `scripts/colab_maintenance_20261021`, `research/kaggle_adapter_20261024`, B1 deployment source beneath `webhelp` | Historical provider-specific adapters and locks. Choose the original job contract and independently verify live ownership before a provider mutation. |
| Other project modules | `extensions/manipulation_lab`, `extensions/can_r2`, existing research and fixture source | Keep each task's original action semantics, dependency lock and gate. Compacted historical reports use the old repo or Drive locators for original bytes. |
| Skills and Ops | `.agents/skills`, `.ops`, `devin`, `.devin` | All eight bounded project skill trees and the DoAstra-specific operations reference. The portable local Ops helper coordinates development. Provider and research state stays with each original writer. |

Excluded payloads include caches, browser profiles, full training data, weights, wheels, duplicated historical plan snapshots, repeat render outputs, and protected configuration. The [Drive locator index](evidence/ARTIFACTS.md) names verified archives. A small subset of required S1 inputs and irreducible result tables is vendored and explicitly listed in the [evidence inventory](evidence/INVENTORY.json).

## Minimal Linux development environment

The common setup uses Git and Python 3.11 or later, with no Python packages, container pulls, local GPU, or cloud credentials. Verification reads compact files and runs the real `spatial status` CLI and the core unit suite in offline mode.

```bash
python3 -B scripts/devin/check_bundle.py --verify-manifest
python3 -B devin/evidence/verify.py
```

Use `--verify-manifest` for the pristine delivered snapshot. On a topic branch with intentional file changes, run the check without that flag. The check returns logical repo payload and free disk. Use `du -sh .git .` to measure actual space. No command in this section requests compute, restores weights, or fetches artifacts.

For selected NumPy/SciPy offline analysis and the corresponding test modules, create one per-task environment only when needed. The following versions match the published Windows audit use of NumPy/SciPy, with pytest omitted for stdlib tests. Colab and Kaggle use their own frozen dependencies.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir 'numpy==2.2.6' 'scipy==1.15.3'
```

Do not use the old PowerShell runtime as a Linux launcher. For a CPU reproduction or plotting path, inspect its imports and source requirements first. Additional dependencies and acceptance apply to the specific paper or research contract. For heavy native evaluation or training, use the exact remote environment archive, provider, or per-job declaration in the archived work package. The mainline Colab CLI lock is at `scripts/colab_cli_20261020/requirements-cli.lock`. The CubePlace module declares its environment in `extensions/manipulation_lab/{pyproject.toml,requirements.lock}`. Can repair and recovery lock files live in their respective `extensions/can_r2` packages. Source records that contain a Windows runtime path are locators for the original evidence and operator.

Read the [cloud continuation runbook](CLOUD.md) before taking a provider task. It identifies the Windows owner paths and the native Linux commands.

## Refreshing the source snapshot

The original coordinator can run `scripts/devin/export_source.py --source ORIGINAL_PROJECT --output NEW_STAGING_DIRECTORY` against the existing original clone after reviewing additions and updating its pinned refs. The optional `--ops-skill` takes the project-owned operations skill directory. The exporter reads Git blobs and captured working files, applies path and credential-shape filters, writes hashes, and refuses to overwrite a materially different output. It reads no model checkpoint. Keep original historical branches and Git history in the old private repository. Import only task-authorized, reviewed files to a topic branch here. Re-stage exact compact evidence and the portable configuration where it changes, run the checks, and checkpoint the reviewed scope. Compare scope and file hashes so a fresh export does not overwrite concurrent Devin changes.
