"""Read-only combined Smol overlay probe; no model, network, or training calls."""
from __future__ import annotations

import importlib
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".runtime/smol_install077/site"
EXTRA = ROOT / ".runtime/smol_install078/site_extra"
OUT = ROOT / "reports/b1_second_task_20261029/smol_install078"
sys.path[:0] = [str(EXTRA), str(BASE)]

expected = [
    "transformers", "accelerate", "av", "datasets", "draccus", "einops", "mergedeep",
    "packaging", "typing-inspect", "deepdiff", "diffusers", "fsspec", "huggingface-hub",
    "imageio", "orderly-set", "pyarrow", "pyserial", "pyyaml-include", "safetensors",
    "tokenizers", "torchvision", "tqdm",
]
versions = {}
for dist in metadata.distributions(path=[str(EXTRA), str(BASE)]):
    name = dist.metadata.get("Name")
    if name:
        versions[name.lower()] = dist.version

imports = {}
for module in ["pyarrow", "safetensors", "tokenizers", "av", "torchvision"]:
    try:
        mod = importlib.import_module(module)
        imports[module] = {"status": "IMPORT_OK", "version": getattr(mod, "__version__", None)}
    except Exception as exc:
        imports[module] = {"status": "IMPORT_FAILED", "error_type": type(exc).__name__, "error": str(exc)[:500]}

result = {
    "overlay_paths": [str(EXTRA), str(BASE)],
    "expected_distribution_count": len(expected),
    "found_distribution_count": len({k for k in versions if k in expected}),
    "missing_distributions": [x for x in expected if x not in versions],
    "versions": {x: versions.get(x) for x in expected},
    "all_expected_metadata_present": all(x in versions for x in expected),
    "restricted_imports": imports,
    "network_calls": False,
    "model_load": False,
    "native_simulation": False,
    "training": False,
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "PROBE_COMBINED.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
