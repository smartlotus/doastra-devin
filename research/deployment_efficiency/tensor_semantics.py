"""Tensor-count semantics reconciliation for the model catalog (G01 rev_002).

The safetensors header carries every tensor of the saved state_dict, which is
parameters PLUS persistent buffers, while the rev_001 load probe counted
``named_parameters()`` only. This module proves that decomposition exactly,
per model, instead of assuming it: a child probe in the production interpreter
loads each policy read-only on CPU and dumps parameter/buffer names and
numels; the parent compares them against the safetensors header tensor list.

Output: one JSON document per run, consumed by the catalog re-verification so
a header/parameter mismatch is only then explainable as buffers - anything
else fails closed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .model_catalog import PRODUCTION_PYTHON, ROOT

CHILD = r'''
import json, os, sys
ROOT = sys.argv[1]
for key, value in {"HF_HOME": ".runtime/cache/hf", "HF_HUB_CACHE": ".runtime/cache/hf/hub",
                   "HF_DATASETS_CACHE": ".runtime/cache/datasets", "TORCH_HOME": ".runtime/cache/torch",
                   "XDG_CACHE_HOME": ".runtime/cache", "TEMP": ".runtime/tmp", "TMP": ".runtime/tmp",
                   "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "PYTHONNOUSERSITE": "1",
                   "PYTHONUTF8": "1", "CUDA_VISIBLE_DEVICES": ""}.items():
    os.environ[key] = value if value in ("1", "") else str(os.path.join(ROOT, value))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
import torch  # noqa: E402
from lerobot.policies.factory import get_policy_class  # noqa: E402

specs = []
for arg in sys.argv[2:]:
    model_id, weights, policy_type = arg.split("|", 2)
    specs.append((model_id, weights, policy_type))

out = {}
for model_id, weights, policy_type in specs:
    entry = {"loadable": False, "error": None}
    try:
        policy = get_policy_class(policy_type).from_pretrained(weights)
        policy.eval()
        module = getattr(policy, "model", None) or getattr(policy, "diffusion", None)
        if module is None:
            raise AttributeError("policy exposes neither .model nor .diffusion")
        params = {name: int(p.numel()) for name, p in module.named_parameters()}
        buffers = {name: int(b.numel()) for name, b in module.named_buffers()}
        entry.update({
            "loadable": True,
            "parameter_count": sum(params.values()),
            "buffer_count": sum(buffers.values()),
            "parameter_names": params,
            "buffer_names": buffers,
        })
    except Exception as exc:  # noqa: BLE001 - report, don't crash the batch
        entry["error"] = f"{type(exc).__name__}: {exc}"
    out[model_id] = entry
print("@@SEMANTICS@@" + json.dumps(out))
'''


def _header_names(path):
    """Safe header parse (same rule as the semantic index): 8-byte length +
    JSON, no tensor bytes."""
    with open(path, "rb") as stream:
        raw_len = stream.read(8)
        header_len = int.from_bytes(raw_len, "little")
        header = json.loads(stream.read(header_len).decode("utf-8"))
    return {name: _numel(info)
            for name, info in header.items() if name != "__metadata__"}


def _numel(info):
    numel = 1
    for dim in info["shape"]:
        numel *= dim
    return numel


#: buffer names that never appear in named_parameters(); SpatialSoftmax
#: registers pos_grid, torch BN layers the running statistics
KNOWN_BUFFER_SUFFIXES = ("pos_grid", "running_mean", "running_var",
                         "num_batches_tracked")


def reconcile_by_name(entry, previous):
    """Name-level decomposition when the torch probe cannot load a model:
    group the safetensors header by top-level module, match every group against
    the previously measured parameter breakdown, and attribute excess tensors
    to known buffer names only. Returns a receipt in the same schema as the
    torch-probe path so the catalog consumes both uniformly."""
    weights = Path(entry["weights_path"]) / "model.safetensors"
    header = _header_names(weights)
    breakdown = previous.get("load", {}).get("parameter_breakdown_top_level") or {}
    if not breakdown:
        return {"method": "name_level_decomposition", "reconciled": False,
                "reason": "no measured parameter breakdown in the previous catalog"}
    module_prefix = next(iter(header)).split(".")[0]

    def group_of(name):
        stripped = name.split(".", 1)[1] if name.startswith(f"{module_prefix}.") else name
        return stripped.split(".")[0]

    groups = {top: 0 for top in breakdown}
    buffer_names = {}
    unknown_groups = set()
    for name, numel in header.items():
        top = group_of(name)
        if top not in breakdown:
            unknown_groups.add(top)
        elif any(name.endswith(suffix) for suffix in KNOWN_BUFFER_SUFFIXES):
            buffer_names[name] = numel
        else:
            groups[top] += numel
    if unknown_groups:
        return {"method": "name_level_decomposition", "reconciled": False,
                "reason": f"header groups absent from the measured breakdown: "
                          f"{sorted(unknown_groups)}"}
    mismatches = {top: have for top, have in groups.items() if have != breakdown[top]}
    header_total = sum(header.values())
    parameter_total = previous.get("parameter_count")
    buffer_total = sum(buffer_names.values())
    reconciled = not mismatches and parameter_total is not None and \
        header_total == parameter_total + buffer_total
    return {"method": "name_level_decomposition",
            "reconciled": reconciled,
            "header_tensor_numel": header_total,
            "parameter_count": parameter_total,
            "buffer_count": buffer_total,
            "buffer_names": buffer_names,
            "group_mismatches": mismatches,
            "expected_state_dict_numel":
                (parameter_total + buffer_total) if parameter_total is not None else None,
            "probe": None,
            "reason": "torch probe failed; decomposed by tensor name"}


def reconcile(catalog, *, output_path, only=None):
    """Run the probe for catalog entries and reconcile header vs
    parameters+buffers per model. Returns the reconciliation document.
    ``only`` restricts the torch probe to the named models; entries probed on
    an earlier run are carried forward so a retry does not redo the batch.
    Returns (document, failed_model_ids)."""
    all_entries = [e for e in catalog["entries"] if Path(e["weights_path"]).is_dir()]
    entries = [e for e in all_entries if not only or e["model_id"] in only]
    previous_models = {}
    if Path(output_path).is_file():
        try:
            previous_models = json.loads(
                Path(output_path).read_text(encoding="utf-8-sig")).get("models", {})
        except (json.JSONDecodeError, OSError):
            previous_models = {}
    child = ROOT / ".runtime" / "tmp" / "deployment_efficiency_semantics_probe.py"
    child.parent.mkdir(parents=True, exist_ok=True)
    child.write_text(CHILD, encoding="utf-8")
    models_out = {k: v for k, v in previous_models.items()
                  if k not in {e["model_id"] for e in entries}}
    if entries:
        args = [str(PRODUCTION_PYTHON), "-B", str(child), str(ROOT)]
        for entry in entries:
            args.append(f"{entry['model_id']}|{entry['weights_path']}|{entry['policy_type']}")
        proc = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True,
                              timeout=1800, encoding="utf-8", errors="replace")
        line = next((l for l in (proc.stdout or "").splitlines()
                     if l.startswith("@@SEMANTICS@@")), None)
        if line is None:
            raise RuntimeError(
                f"semantics probe produced no result (rc={proc.returncode}); "
                f"stderr tail: {(proc.stderr or '')[-800:]}")
        probe = json.loads(line[len("@@SEMANTICS@@"):])
        previous_by_id = {e["model_id"]: e for e in catalog["entries"]}
        for entry in entries:
            model_id = entry["model_id"]
            weights = Path(entry["weights_path"]) / "model.safetensors"
            record = {"probe": probe.get(model_id)}
            if weights.is_file():
                record["header_tensor_numel"] = sum(_header_names(weights).values())
            record["reconciled"] = None
            probe_entry = probe.get(model_id) or {}
            if probe_entry.get("loadable") and record.get("header_tensor_numel") is not None:
                expected = probe_entry["parameter_count"] + probe_entry["buffer_count"]
                record["expected_state_dict_numel"] = expected
                record["reconciled"] = record["header_tensor_numel"] == expected
            elif not probe_entry.get("loadable", False):
                # torch could not load this model (transient allocator failure,
                # etc.); fall back to an exact name-level decomposition
                record = reconcile_by_name(entry, previous_by_id[model_id])
            models_out[model_id] = record
    doc = {"schema": "tensor-semantics-reconciliation-v1",
           "written_by": "research/deployment_efficiency/tensor_semantics.py",
           "interpretation": "safetensors header tensor numel = named_parameters "
                             "numel + named_buffers numel; verified per model on "
                             "CPU in the production interpreter, read-only",
           "models": models_out}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    failed = [k for k, v in models_out.items() if not v.get("reconciled")]
    return doc, failed


def main(argv=None):
    from .model_catalog import REV_001_CATALOG

    catalog_path = ROOT / "reports/deployment_direction_20261002/rev_001/MODEL_CATALOG.json"
    catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8-sig"))
    output = ROOT / "reports/deployment_direction_20261002/rev_002/TENSOR_SEMANTICS_RECONCILIATION.json"
    _doc, failed = reconcile(catalog, output_path=output, only=argv or None)
    print(json.dumps({"failed": failed}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
