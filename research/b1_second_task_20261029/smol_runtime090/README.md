# Four-artifact minimal Smol overlay

Evidence: `reports/b1_second_task_20261029/smol_runtime090/ARTIFACTS.json`.
Local wheelhouse: `.runtime/smol_runtime090/wheels/` (four exact wheels).

## Read-only verification from project root

```powershell
& C:/Users/28389/anaconda3/python.exe -B research/b1_second_task_20261029/smol_runtime090/verify.py
```

`close_overlay.py` records build provenance. Do not rebuild to replace the frozen
wheel; use the exact wheel hash in overlay.lock and ARTIFACTS.json. Runtime artifacts
are local outputs; source/report Git backup alone does not transport the wheelhouse.

## Offline install command for an admitted Linux runtime

Restore the frozen cloud base manifest first. Stage exactly the four wheels from
ARTIFACTS.json into `/work/smol_runtime090/wheels` and stage overlay.lock at
`/work/smol_runtime090/overlay.lock`. Use a new exclusive target directory.

```bash
python -m pip install --no-index --no-deps --no-compile --require-hashes \
  --find-links /work/smol_runtime090/wheels \
  --target /work/smol_runtime090/overlay \
  -r /work/smol_runtime090/overlay.lock
```

This command has not been executed. Do not install the historical 22-wheel local
overlay over the cloud base. This four-wheel addition leaves the eight exact cloud
versions pinned, including torchvision 0.25.0+cu128. Run runtime085's import/config
probe with its explicit overlay sys.path and existing fresh Root admission receipt;
this artifact closure grants no runtime, model, training or provider authorization.

The built docopt wheel is universal pure Python. tokenizers remains a Linux x86_64
cp39-abi3 wheel and was checked as an artifact only, without native import here.
