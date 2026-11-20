"""L1-M01 CPU acceptance on the real V3 scoped bundle (re-runnable, deterministic).

Runs offline on CPU: builds the EE-relative statistics twin of the actual
bundle24, drills one frozen-contract update over it with a stub policy, and
re-records the FK admission check.  Writes CPU_ACCEPTANCE.json next to this
script's report directory.  No GPU, no rollout, no environment step.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

SRC_BUNDLE = ROOT / "runs/l1_visual_shift_v3_prepare_20260929/bundle24.json"
OUT_DIR = ROOT / ".runtime/rc0_m01"
XML = Path("C:/Users/28389/Desktop/lerobot/so101-workspace/reference/pushT-so100/"
           "chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml")
EPISODE_ROOT = ROOT / "runs/campaign_20260906_133552_3b44e6f2/expert_collection/episodes"


def main():
    from research.generalization import ee_reference_rc0 as ref

    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fk = ref.EeFK(XML)
    core = ref._spatial_core()

    # 1. EE-relative statistics twin of the real scoped bundle.
    out_bundle = OUT_DIR / "bundle24_ee_rel.json"
    if out_bundle.exists():
        out_bundle.unlink()
    ref.build_ee_relative_bundle(SRC_BUNDLE, out_bundle, fk)
    src = core.read_json(SRC_BUNDLE)
    rel = core.read_json(out_bundle)
    from spatial.core import file_hash

    bundle_record = {
        "source_bundle": str(SRC_BUNDLE.relative_to(ROOT)),
        "source_sha256": file_hash(SRC_BUNDLE),
        "ee_rel_bundle": str(out_bundle.relative_to(ROOT)),
        "ee_rel_sha256": file_hash(out_bundle),
        "train_ids_count": len(rel["train_ids"]),
        "catalog_identical": src["catalog"] == rel["catalog"],
        "ids_identical": (src["train_ids"], src["validation_ids"])
        == (rel["train_ids"], rel["validation_ids"]),
        "shared_scale_std": rel["stats"]["action"]["std"],
        "shared_scale_equals_source": rel["stats"]["action"]["std"]
        == src["stats"]["action"]["std"],
        "rel_mean": rel["stats"]["action"]["mean"],
        "rel_min": rel["stats"]["action"]["min"],
        "rel_max": rel["stats"]["action"]["max"],
        "state_image_stats_identical":
            rel["stats"]["observation.state"] == src["stats"]["observation.state"]
            and rel["stats"]["observation.images.cam_top"]
            == src["stats"]["observation.images.cam_top"]
            and rel["stats"]["observation.images.cam_side"]
            == src["stats"]["observation.images.cam_side"],
    }

    # 2. One frozen-contract update drill over the real bundle with a stub policy.
    from research.generalization import student_contract_v3 as contract

    recipe = {"microbatch": 4, "accumulate": 4, "clip": 1e6, "updates": 1, "warmup": 1,
              "seed": 4407, "lr": 1e-4, "weight_decay": 0.0, "checkpoint_every": 100,
              "hours": 1e9}

    drill_record = run_drill(ref, contract, rel, src, fk, recipe)

    # 3. FK admission re-check is pinned by the M00 test suite; recorded as note.
    fk_record = {"note": "covered by tests/test_generalization_ee_reference_rc0.py; "
                         "max error 3.6e-04 m over 12 episodes / 1121 frames (M00)"}

    elapsed = time.perf_counter() - started
    acceptance = {
        "schema": "l1-m01-cpu-acceptance-v1",
        "date": "2026-09-30",
        "task": "L1-M01 RC0 minimal representation adapter",
        "authorization_level": "CPU_OFFLINE",
        "bundle": bundle_record,
        "update_drill": drill_record,
        "fk_admission": fk_record,
        "test_suites": run_pytest(["tests/test_generalization_ee_relative_rc0_m01.py",
                                   "tests/test_generalization_ee_reference_rc0.py"]),
        "regression_suites": run_pytest(["tests/test_generalization_adapters.py",
                                         "tests/test_generalization_research.py"]),
        "elapsed_seconds": round(elapsed, 3),
        "frozen_engineering_gate": {
            "fk_tolerance_m": ref.FK_TOLERANCE_M,
            "round_trip_tolerance_m": ref.ROUND_TRIP_TOLERANCE_M,
            "chunk_size": ref.CHUNK_SIZE,
        },
    }
    report = ROOT / "reports/l1_model_master_20260929/m01_adapter/CPU_ACCEPTANCE.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(acceptance, indent=1), encoding="utf8")
    print("wrote", report)


def np_random_state():
    import numpy as np

    return np.random.get_state()[1][:3].copy()


def run_drill(ref, contract, rel, src, fk, recipe):
    import torch

    from spatial.student_data import CachedDataset, SampleStream

    class DrillPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(2, 2)
            self.seen = []

        def forward(self, batch):
            self.seen.append({k: v.clone() for k, v in batch.items()})
            loss = (self.proj(batch["action"]) - batch["action"]).abs().mean()
            return loss, {}

        def predict_action_chunk(self, batch):
            return self.proj(batch["action"])

    dataset = CachedDataset(str(ROOT / ".runtime/rc0_m01/bundle24_ee_rel.json"),
                            rel["train_ids"])
    stream = SampleStream([r["frames"] for r in dataset.rows], recipe["seed"] + 10000)
    policy = DrillPolicy()
    calls = []

    def inner(batch):
        calls.append(1)
        return batch

    pre = ref.EeRelativePre(inner, fk)
    optimizer = torch.optim.SGD(policy.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
    import numpy as np

    before = np.random.get_state()[1][:3].copy()
    row = contract.update(policy, pre, optimizer, scheduler, dataset, stream, recipe,
                          augmentation=None, device="cpu")
    after = np.random.get_state()[1][:3].copy()

    replay = SampleStream([r["frames"] for r in dataset.rows], recipe["seed"] + 10000)
    drawn = [replay.draw(recipe["microbatch"]) for _ in range(recipe["accumulate"])]
    max_target_error = 0.0
    for slot, pairs in enumerate(drawn):
        for row_index, (ep, t) in enumerate(pairs):
            observed = policy.seen[slot]["action"][row_index].numpy().astype(float)
            anchor = fk.ee_xy(policy.seen[slot]["observation.state"][row_index].numpy()
                              .astype(float))
            frames = dataset.rows[ep]["frames"]
            cache = Path(src["catalog"][rel["train_ids"][ep]]["cache"])
            original = np.load(cache / "action_xy.npy", mmap_mode="r")
            for h in range(ref.CHUNK_SIZE):
                s = min(t + h, frames - 1)
                expected = np.asarray(original[s], dtype=np.float64) - anchor
                max_target_error = max(max_target_error,
                                       float(np.abs(observed[h] - expected).max()))
    return {"updates": 1, "microbatch": recipe["microbatch"],
            "accumulate": recipe["accumulate"],
            "pre_applications": len(calls),
            "pre_applications_expected": recipe["accumulate"],
            "loss": row["loss"], "loss_finite": bool(np.isfinite(row["loss"])),
            "rng_state_unchanged": bool((before == after).all()),
            "max_window_target_error_m": max_target_error,
            "target_error_within_round_trip_gate":
                max_target_error <= ref.ROUND_TRIP_TOLERANCE_M}


def run_pytest(paths):
    result = subprocess.run([sys.executable, "-m", "pytest", *paths, "-q"],
                            capture_output=True, text=True, cwd=str(ROOT))
    tail = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    return {"paths": paths, "exit_code": result.returncode, "summary": tail}


def np_load(path, frames):
    import numpy as np

    array = np.load(path, mmap_mode="r")
    return array[:frames] if frames else array


if __name__ == "__main__":
    main()
