"""S5 training child (runs inside the restored venv on Colab T4).

Wraps research/generalization/student_contract_v3.run() — the fixed path that
applies the pre-processor exactly once per micro-batch. Checkpoints land at
<run>/checkpoints/step_NNNNNN in lerobot save_pretrained format.

Env: S5_UPDATES, S5_SEED, S5_CKPT_EVERY, S5_BUNDLE (bundle.json),
     S5_RUNDIR (under PROJ), S5_NAME,
     S5_ARM ("abs" default; "rel" builds the EE-relative stats twin bundle
             and trains through build_model_ee_rel from ee_reference_rc0).
Args: PROJ_ROOT CONTRACT_DIR
"""
import json, os, sys, time
from pathlib import Path

PROJ = Path(sys.argv[1]).resolve()
CONTRACT = Path(sys.argv[2]).resolve()

RT = PROJ / ".runtime"
for k, v in {
    "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HF_DATASETS_CACHE": "hf/datasets",
    "TORCH_HOME": "cache/torch", "TORCH_EXTENSIONS_DIR": "torch_ext",
    "MPLCONFIGDIR": "mpl", "XDG_CACHE_HOME": "cache", "TEMP": "tmp", "TMP": "tmp",
    "TMPDIR": "tmp", "CUDA_CACHE_PATH": "cuda_cache", "NUMBA_CACHE_DIR": "numba",
}.items():
    (RT / v).mkdir(parents=True, exist_ok=True)
    os.environ[k] = str(RT / v)
os.environ["HF_HUB_OFFLINE"] = "1"
os.chdir(PROJ)
sys.path.insert(0, str(PROJ / "src"))
sys.path.insert(0, str(CONTRACT))

import spatial.core as core
core.SOURCE = Path(os.environ.get("S5_SRC", PROJ.parent / "source")).resolve()
from spatial.student_train import train_spec
from student_contract_v3 import train

BUNDLE = Path(os.environ["S5_BUNDLE"])
RUN = Path(os.environ["S5_RUNDIR"])
c = train_spec()
c["updates"] = int(os.environ.get("S5_UPDATES", "5000"))
c["seed"] = int(os.environ.get("S5_SEED", "101"))
c["checkpoint_every"] = int(os.environ.get("S5_CKPT_EVERY", "5000"))

build_model = None
if os.environ.get("S5_ARM") == "rel":
    # EE-relative arm: deterministic stats twin of the scoped bundle + contract's
    # injectable build_model wrapping the standard pre in EeRelativePre.
    sys.path.insert(0, str(PROJ))
    from research.generalization.ee_reference_rc0 import (
        EeFK, EeRelativePre, build_ee_relative_bundle)
    from spatial.core import source_files
    from spatial.student_train import make_student
    fk = EeFK(source_files()["xml"])
    rel = BUNDLE.parent.parent / f"{BUNDLE.parent.name}_rel" / "bundle.json"
    if not rel.exists():
        build_ee_relative_bundle(BUNDLE, rel, fk)
    BUNDLE = rel

    def build_model(stats, c):
        policy, pre, post, optimizer, scheduler = make_student(stats, c)
        return policy, EeRelativePre(pre, fk), post, optimizer, scheduler

data = json.loads(BUNDLE.read_text())
t0 = time.time()
result = train(RUN, BUNDLE, data["train_ids"], c, build_model=build_model)
print(json.dumps({"S5_TRAIN_DONE": True, "updates": c["updates"], "seed": c["seed"],
                  "wall_s": round(time.time() - t0, 1),
                  "terminal": result}, default=str), flush=True)
