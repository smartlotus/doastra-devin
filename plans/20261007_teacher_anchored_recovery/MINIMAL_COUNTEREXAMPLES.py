"""Local, CPU-only counterexamples derived from reviewed control-flow snippets.

These are NOT the user's project regression tests, checkpoint evaluations,
or evidence that BatchNorm is the main cause of task failure.
Run: python MINIMAL_COUNTEREXAMPLES.py
Requires torch for the BN and normalization examples.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.manual_seed(7)

def bn_counterexample():
    model = torch.nn.Sequential(torch.nn.BatchNorm2d(1), torch.nn.Dropout(0.5))
    x = torch.arange(16, dtype=torch.float32).reshape(4, 1, 2, 2) + 10.0
    observed_modes = []
    model[0].register_forward_pre_hook(
        lambda module, args: observed_modes.append(bool(module.training))
    )

    # Reproduces the mode-changing control flow in probe_input.
    def old_measurement():
        model.eval()
        with torch.no_grad():
            return model(x).clone()

    a = old_measurement()
    model[0].train()
    b = old_measurement()  # This silently sets BN back to eval.

    # Correctly hold dropout OFF and change ONLY the BN statistics source.
    model.eval()
    model[0].train()
    with torch.no_grad():
        c = model(x).clone()
    assert observed_modes == [False, False, True]
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)
    return {
        "observed_bn_training_flags": observed_modes,
        "legacy_comparison_bit_identical": torch.equal(a, b),
        "corrected_mode_max_abs_output_difference": float((a - c).abs().max()),
        "scope": "toy model proves the measurement control-flow defect only"
    }

# Minimal source-equivalent constructor/normalizer from spatial_student.py.
class ReviewedNormalizer:
    def __init__(self, document):
        stats = document["stats"]
        self.image_mode = document["image_mode"]
        self.eps = float(document.get("eps", 1e-8))
        self.image_stats = stats["images"]

    def normalize_images(self, camera, tensor):
        mean = torch.as_tensor(
            self.image_stats[camera]["mean"], dtype=tensor.dtype,
            device=tensor.device).view(3, 1, 1)
        std = torch.as_tensor(
            self.image_stats[camera]["std"], dtype=tensor.dtype,
            device=tensor.device).view(3, 1, 1)
        return (tensor - mean) / (std + self.eps)

def normalization_counterexample():
    stats = {"images": {"cam_top": {
        "mean": [0.9759205466, 0.9602486668, 0.9303136133],
        "std": [0.1286976805, 0.1510926256, 0.2406252429]
    }}}
    d1 = {"image_mode": "imagenet", "stats": stats}
    d2 = {"image_mode": "train", "stats": stats}
    x = torch.full((3, 1, 1), 0.5)
    y1 = ReviewedNormalizer(d1).normalize_images("cam_top", x)
    y2 = ReviewedNormalizer(d2).normalize_images("cam_top", x)
    image_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    image_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    intended = (x - image_mean) / (image_std + 1e-8)
    assert torch.equal(y1, y2)
    assert not torch.allclose(y1, intended)
    return {
        "changing_mode_string_only_changes_output": not torch.equal(y1, y2),
        "actual_output_at_x_half": y1.flatten().tolist(),
        "imagenet_constant_output_at_x_half": intended.flatten().tolist(),
        "scope": "source-equivalent normalization excerpt; no project weights"
    }

def schema_and_metric_examples():
    def loader(doc):
        if doc.get("schema") != "g05-data-bundle-v1":
            raise ValueError("unexpected bundle schema")
        return doc
    try:
        loader({"schema": "rbc-extended-data-bundle-v1"})
    except ValueError as exc:
        mismatch = str(exc)
    else:
        raise AssertionError("expected the reviewed schema mismatch")
    errors_mm = torch.tensor([[1.0, 3.0], [2.0, 6.0]])
    return {
        "extended_bundle_rejected_by_reviewed_loader": mismatch,
        "mae_per_coordinate_mm": float(errors_mm.abs().mean()),
        "mean_L1_per_action_mm": float(errors_mm.abs().sum(-1).mean()),
        "note": "These are different metrics, even though both have mm units."
    }

def exact_calculations():
    n, z = 20, 1.959963984540054
    wilson_upper_zero = (z*z)/(n+z*z)
    paired_p = 2 * (0.5 ** 5)
    return {
        "zero_of_twenty_wilson95_upper": wilson_upper_zero,
        "mcnemar_two_sided_exact_0_vs_5_discordance": paired_p,
        "normalization_beta_mm": [
            0.02*(0.37705761194229126-0.11483706533908844)/2*1000,
            0.02*(0.13872121274471283+0.13682323694229126)/2*1000
        ],
        "interpretation": (
            "Conditional descriptive calculations, not repeated-training inference; "
            "no multiple-comparison correction or confirmatory claim."
        )
    }

if __name__ == "__main__":
    result = {
        "execution_location": "assistant isolated CPU container, NOT user workspace",
        "torch_version": torch.__version__,
        "project_gpu_training_or_rollout_executed": False,
        "bn_control_flow": bn_counterexample(),
        "normalization_mode": normalization_counterexample(),
        "schema_and_units": schema_and_metric_examples(),
        "calculations": exact_calculations()
    }
    target = Path(__file__).with_suffix(".json")
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
