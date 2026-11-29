"""S6b roundtrip consistency check for the EE-relative serving path.

Reproduces the exact decode chain of the eval wrapper and quantifies the
per-step decode deviation on 20 home demos, in three configurations:

  legacy   — the defective production path: denormalize observation.state
             with the legacy so100-pusht dataset stats (what shipped in S6/S7)
  ckpt     — the repaired path: denormalize with the checkpoint's own training
             stats (what the input normalization actually uses)
  control  — exact inverse sanity check (must be ~1e-16)

Usage:
  python3 -B sprint/lanes/arm/job/s6b_roundtrip.py PROJ_ROOT S4_DEMOS_TAR CKPT_DIR

Prints a JSON object with FK self-check error and decode deviation stats (mm).
"""
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from research.generalization.ee_reference_rc0 import EeFK  # noqa: E402

XML = Path(sys.argv[1]).resolve().parent / "source" / \
    "reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml"

# legacy so100-pusht dataset stats (source/work/data/so100-pusht/meta/stats.json)
LEG_MEAN = np.array([0.0028, -1.7274, 2.1028, 1.1447, -0.002])
LEG_STD = np.array([0.3473, 0.4722, 0.5518, 0.1236, 0.3466])

fk = EeFK(str(XML))

# checkpoint training stats, read from the checkpoint's own preprocessor
from safetensors import safe_open  # noqa: E402

sp = Path(sys.argv[3]) / "policy_preprocessor_step_3_normalizer_processor.safetensors"
with safe_open(str(sp), framework="numpy") as f:
    CK_MEAN = f.get_tensor("observation.state.mean")
    CK_STD = f.get_tensor("observation.state.std")

tar = tarfile.open(sys.argv[2])
names = [n for n in tar.getnames() if n.endswith(".npz")][:20]
assert len(names) == 20, f"need 20 demos, found {len(names)}"

fk_selfcheck = 0.0
dev = {"legacy": [], "ckpt": [], "control": []}
for n in names:
    d = np.load(io.BytesIO(tar.extractfile(n).read()))
    js, ee = d["joint_state"], d["ee_xy"]
    for i in (0, len(js) // 2, len(js) - 1):
        fk_selfcheck = max(fk_selfcheck, float(np.linalg.norm(fk.ee_xy(js[i]) - ee[i])))
    z = (js - CK_MEAN) / CK_STD  # serving input normalization uses ckpt stats
    for label, (m, s) in (("legacy", (LEG_MEAN, LEG_STD)), ("ckpt", (CK_MEAN, CK_STD)),
                          ("control", (CK_MEAN, CK_STD))):
        raw = z * s + m
        if label == "control":
            dev[label].append(float(np.abs(raw - js).max()))
            continue
        for i in range(len(js)):
            dev[label].append(float(np.linalg.norm(fk.ee_xy(raw[i]) - fk.ee_xy(js[i]))))

out = {"fk_selfcheck_max_mm": round(fk_selfcheck * 1000, 3), "n_demos": 20}
for label in ("legacy", "ckpt", "control"):
    a = np.array(dev[label])
    scale = 1.0 if label == "control" else 1000.0
    unit = "rad" if label == "control" else "mm"
    out[label] = {"unit": unit, "mean": round(float(a.mean()) * scale, 3),
                  "p50": round(float(np.percentile(a, 50)) * scale, 3),
                  "p95": round(float(np.percentile(a, 95)) * scale, 3),
                  "max": round(float(a.max()) * scale, 3)}
print(json.dumps(out, indent=1, sort_keys=True))
