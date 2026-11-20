# ModelScope AMD preparation

Current 2026-10-29 status: user closed the instance;0/250 formal updates. See the environment README and `reports/pi0_modelscope_amd_20261028/LESSONS_20261029.md` for the latest instructions. `bootstrap.py` runs a bounded artifact-network gate followed by this unchanged system diagnostic; system failure is not independent-venv qualification. No installation or training is automatic.


Owner: root-delegated `pi0_amd_audit`; exclusive scope is this directory. Root owns Git, provider operations, shared handoff and scientific contracts. This module does not launch Pi0 or install anything. It is independent of historical Colab/A100 bindings.

Upload this entire small directory to the existing Linux ModelScope Notebook. Use the notebook's **existing HIP Python**, not the historical CUDA environment. Run from its terminal:

```bash
python -B prepare.py --run /absolute/existing/persistent/parent/amd_preflight_001
```

The parent must exist and the run directory must not exist. A repeated command refuses overwrite. First stage executes the byte-identical user-plan `06_amd_preflight.py` copy, checked against `original.sha256`. It writes its original result into the fresh run. Then full, untruncated pip freeze/check outputs are captured separately. Finally a separate process requires Linux, HIP, visible GPU, native BF16 and a reported gfx architecture; it runs only a 32x32 BF16 matmul/backward and exact CPU tensor save/reload. No optimizer, Pi0, weights, download, installation or Torch replacement occurs. The original preflight also contains a tiny float32 GPU operation and a JAX device query; it is preserved unchanged, not represented as BF16 qualification.

The bounded pipeline permits 720 seconds total (stage caps 180/60/60/180 seconds), kills timed-out Linux process groups, records exit codes, and requires 3 GiB free before creating a run and each child. Logs are complete files. This floor is an admission check, not a continuous disk reservation. Original probe errors are preserved; package evidence is still collected, and failed prerequisites prevent the BF16 stage. `SMALL_TENSOR_PASS_NOT_PI0` proves only these small operations. It does not qualify Pi0, performance, deterministic training recovery or native simulation. Hardware snapshots include RAM `/proc/meminfo`, disk, GPU architecture/memory and Torch/HIP versions. Retain the whole run for retrieval.

## Next environment deployment (not executed by this tool)

The advertised ModelScope image is CPython3.12/HIP, while the historical package is CPython3.13/Torch2.10.0+cu128. Do **not** restore its CUDA wheelhouse, cp313 SciPy/MuJoCo wheels or invoke the old Colab launcher. Record actual preflight versions first. Create an independent venv without system-site-packages. The observed Torch2.12 conflicts with the pinned LeRobot source; follow the cached offline installation workflow in `../pi0_modelscope_env_20261028/README.md`. Do not modify global packages. Check Torch version, HIP, location and complete freeze before/after any approved installation.

Preserve LeRobot0.4.4 source commit `8fff0fde7c79f23a93d845d1a50e985de01f8b8a` and Transformers4.53.3 commit `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`, including real VCS direct_url metadata and the native Pi0/siglip source hashes. Tokenizers0.21.4, SciPy1.14.1, NumPy2.2.6, MuJoCo3.3.7 are historical pins; obtain matching Python3.12 artifacts only after compatibility and dependency review. Do not substitute ordinary stock Transformers. Source identity is checked by existing `core.verify_environment`.

Before any future install, produce a pip `--dry-run --report` in the isolated environment using exact proposed sources and a constraints file pinning the observed torch/torchvision stack. Audit every resolved artifact: reject torch/torchvision/torchaudio replacement, NVIDIA/CUDA packages, CUDA wheels, unreviewed dependency upgrades and builds. A dry-run can contact indexes/download metadata/build backend requirements; it belongs to a separately authorized deployment stage, not this preflight. Do not run an unconstrained `pip install lerobot`. On conflict, stop and report; never use dependency resolution to replace HIP Torch. Prefer reviewed exact sources installed `--no-deps` only after the dependency inventory is satisfied. Preserve installation logs and rerun environment identity checks.

Next Pi0 work needs a new AMD hardware/environment binding and independently qualified determinism path: the existing caller demands CUBLAS config and the old host adapter demands A100/Colab. Keep frozen Base/source/data identities and the 250-update, batch1, seed7101, Base12/candidate12 scientific recipe. Small tensor qualification and historical NVIDIA3+1 recovery do not replace actual AMD Pi0 forward/backward/save/reload qualification. No scientific execution is enabled here.

## Local verification

```powershell
python -B -m unittest discover -s research/pi0_modelscope_amd_20261028 -p test_prepare.py -v
```

Tests use standard-library child processes and mock observations only, never import Torch or probe local GPU. They cover timeout, non-overwrite, low-disk refusal and Linux/HIP/no-GPU rejection. Temporary fixtures remain within this module and are removed by the test harness. Actual ModelScope, HIP and Pi0 execution have not been run by the author.
