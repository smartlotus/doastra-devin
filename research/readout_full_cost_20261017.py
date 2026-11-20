"""Measure full readout-pilot cache, validation, and checkpoint-fixture cost only."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
PLAN = ROOT / "plans/20261017_readout_pilot_preparation"
OUT = ROOT / "reports/readout_full_cost_20261017"
ART = ROOT / "data/standalone_fte_20261017"
RUN = ROOT / "runs/fte_bridge_20261007"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"output outside project: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def windows_for(split, source_receipt):
    from research.skill_recovery import teacher_feature_bridge as bridge

    result = []
    for episode in sorted(split, key=lambda item: item["episode_id"]):
        folder = str(bridge.material_folder(source_receipt, episode["episode_id"]))
        for anchor in range(0, episode["steps"] - 6 + 1, 6):
            result.append({
                "episode_id": episode["episode_id"],
                "anchor": anchor,
                "folder": folder,
                "condition": episode["condition"],
                "reset_seed": episode["reset_seed"],
            })
    return result


def source_paths(windows):
    paths = [
        RUN / "FTE_SPLIT.json",
        RUN / "FEATURES_MANIFEST.json",
        ART / "config.json",
        ART / "features.json",
        ART / "action_stats_6101.json",
        ART / "head_config_6101.json",
        ART / "encoder.safetensors",
    ]
    for window in windows:
        folder = Path(window["folder"])
        paths.extend(folder / name for name in ("cam_top.npy", "cam_side.npy", "joint_state.npy", "action_xy.npy"))
    return sorted(set(paths), key=lambda path: str(path).lower())


def prepare():
    split = read(RUN / "FTE_SPLIT.json")
    receipt = read(RUN / "BRIDGE_CONFIG.json")["source"]["receipt"]
    train = windows_for(split["train"], receipt)
    validation = windows_for(split["validation"], receipt)
    if len(train) != 945 or len(validation) != 223:
        raise ValueError(f"unexpected window counts: train={len(train)}, validation={len(validation)}")

    old_meter = read(PLAN / "METER_CONTRACT.json")
    paths = source_paths(train + validation)
    hashes = {str(path.resolve()): sha(path) for path in paths}
    old_hashes = old_meter.get("inputs", {})
    shared = {
        key: {"old": old_hashes[key], "current": value, "match": old_hashes[key] == value}
        for key, value in hashes.items()
        if key in old_hashes
    }
    shared_ok = bool(shared) and all(item["match"] for item in shared.values())
    contract = {
        "schema": "readout-full-cache-cost-v1",
        "authority": "USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra bounded cost package",
        "scope": "full backbone-feature cache plus fixed-initialization validation and synthetic checkpoint fixtures; no training endpoint",
        "backbones": ["task", "random42001"],
        "readouts": ["GAP", "spatial"],
        "feature_shape": [4, 512, 7, 7],
        "dtype": "float32",
        "train_windows": train,
        "validation_windows": validation,
        "window_origin_cap": 2336,
        "max_wall_s": 1200,
        "max_output_bytes": 2 * 1024**3,
        "min_free_bytes": 1024**3,
        "optimizer_updates": 0,
        "new_physics": 0,
        "new_render": 0,
        "new_teacher_actions": 0,
        "new_roots": 0,
        "validation_cells": 4,
        "validation_head_seed": 6101,
        "validation_readout_seed": 106101,
        "formal_proposal": {
            "updates_total": 24000,
            "models": 8,
            "development_initial_states_per_model": 20,
            "development_rollouts_total": 160,
            "success_definition": "use existing entry-point definition; success and 1000-step cap remain to be checked before formal launch",
            "horizon": "H6 action chunks; verify against existing entry point before launch",
        },
        "shared_meter_input_hash_check": {
            "status": "PASS" if shared_ok else "FAIL",
            "matched_count": sum(item["match"] for item in shared.values()),
            "checked_count": len(shared),
            "entries": shared,
        },
        "input_hashes_before": hashes,
    }
    write_new(PLAN / "FULL_CACHE_CONTRACT.json", contract)
    print(json.dumps({"status": "PREPARED", "train_windows": len(train), "validation_windows": len(validation), "shared_meter_input_hashes": shared_ok}, ensure_ascii=False))


def make_readout(kind):
    import torch
    from torch import nn
    from lerobot.policies.diffusion.modeling_diffusion import SpatialSoftmax

    if kind == "GAP":
        return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 64), nn.ReLU())
    return nn.Sequential(SpatialSoftmax((512, 7, 7), num_kp=32), nn.Flatten(), nn.Linear(64, 64), nn.ReLU())


def load_arrays(folder):
    import numpy as np

    # Explicit copies are the boundary fix: tensors never alias read-only mmap arrays.
    return {
        name: np.array(np.load(Path(folder) / f"{name}.npy", mmap_mode="r"), copy=True)
        for name in ("cam_top", "cam_side", "joint_state", "action_xy")
    }


def run():
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.utils import build_inference_frame
    from research.skill_recovery import teacher_feature_bridge as bridge

    contract = read(PLAN / "FULL_CACHE_CONTRACT.json")
    for path, expected in contract["input_hashes_before"].items():
        if sha(path) != expected:
            raise ValueError(f"input drift before run: {path}")
    if (OUT / "FULL_CACHE_RESULT.json").exists() or (OUT / "FULL_CACHE_FAILURE.json").exists():
        raise FileExistsError("retain existing full-cache outcome")
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    output_bytes = 0
    extraction = []
    validation = []
    checkpoints = []
    warning_records = []

    def guard():
        if time.monotonic() - started > contract["max_wall_s"]:
            raise TimeoutError("1200s full-cache cost cap")
        if (ROOT / "STOP").exists() or (PLAN / "STOP").exists():
            raise RuntimeError("STOP requested")
        if shutil.disk_usage(ROOT).free < contract["min_free_bytes"]:
            raise RuntimeError("free-space guard")
        current = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())
        if current > contract["max_output_bytes"]:
            raise RuntimeError("2GiB persistent-output guard")

    def record_output(path):
        nonlocal output_bytes
        output_bytes = sum(item.stat().st_size for item in OUT.rglob("*") if item.is_file())
        return {"path": path.name, "bytes": path.stat().st_size, "sha256": sha(path), "logical_output_bytes": output_bytes}

    try:
        guard()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.set_num_threads(4)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        cfg = PreTrainedConfig.from_pretrained(str(ART))
        cfg.device = "cuda"
        features = read(ART / "features.json")
        pre, _ = make_pre_post_processors(cfg, pretrained_path=str(ART))
        weights = load_file(str(ART / "encoder.safetensors"))
        names = cfg.image_features.keys()
        source_receipt = read(RUN / "BRIDGE_CONFIG.json")["source"]["receipt"]

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            for origin in contract["backbones"]:
                guard()
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(42001)
                    encoder = DiffusionRgbEncoder(cfg)
                if origin == "task":
                    encoder.backbone.load_state_dict(
                        {key[len("backbone."):]: value for key, value in weights.items() if key.startswith("backbone.")},
                        strict=True,
                    )
                backbone = encoder.backbone.eval().to("cuda")
                for parameter in backbone.parameters():
                    parameter.requires_grad_(False)
                before_hash = bridge.tensor_state_hash(backbone.state_dict()) if hasattr(bridge, "tensor_state_hash") else None
                if before_hash is None:
                    digest = hashlib.sha256()
                    for key, value in sorted(backbone.state_dict().items()):
                        digest.update(key.encode())
                        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
                    before_hash = digest.hexdigest()
                for split_name, windows in (("train", contract["train_windows"]), ("validation", contract["validation_windows"])):
                    maps = []
                    states = []
                    labels = []
                    t0 = time.perf_counter()
                    for window_info in windows:
                        guard()
                        arrays = load_arrays(window_info["folder"])
                        observation_window = bridge.window_observation(arrays, window_info["anchor"])
                        images = []
                        state_window = []
                        with torch.inference_mode():
                            for frame in observation_window:
                                raw = build_inference_frame(observation=frame, ds_features=features, device=torch.device("cuda"))
                                processed = pre(raw)
                                images.append(torch.stack([processed[key] for key in names], dim=1))
                                state_window.append(processed["observation.state"])
                            image_batch = torch.stack(images, dim=1).flatten(0, 2)
                            fmap = backbone(image_batch).detach().cpu().numpy().astype(np.float32, copy=True)
                        maps.append(fmap)
                        states.append(torch.stack(state_window, dim=1)[0].cpu().numpy().astype(np.float32, copy=True))
                        labels.append(np.asarray(arrays["action_xy"][window_info["anchor"]:window_info["anchor"] + 6], dtype=np.float32).copy())
                    maps = np.stack(maps)
                    states = np.stack(states)
                    labels = np.stack(labels)
                    if tuple(maps.shape[1:]) != tuple(contract["feature_shape"]):
                        raise ValueError(f"unexpected map shape: {maps.shape}")
                    cache_path = OUT / f"{origin}_{split_name}_backbone_cache.npz"
                    np.savez_compressed(cache_path, maps=maps, states=states, labels=labels)
                    rec = record_output(cache_path)
                    rec.update({"origin": origin, "split": split_name, "windows": len(windows), "feature_shape": list(maps.shape), "dtype": str(maps.dtype), "elapsed_s": time.perf_counter() - t0, "readout_outputs_cached": False, "auxiliary_inputs_cached": True})
                    extraction.append(rec)
                    del maps, states, labels
                after_digest = hashlib.sha256()
                for key, value in sorted(backbone.state_dict().items()):
                    after_digest.update(key.encode())
                    after_digest.update(value.detach().cpu().contiguous().numpy().tobytes())
                if before_hash != after_digest.hexdigest():
                    raise ValueError(f"frozen backbone changed: {origin}")
                del backbone, encoder
                torch.cuda.empty_cache()
            warning_records = [{"category": type(item.message).__name__, "message": str(item.message)} for item in captured]

        if any("not writable" in item["message"].lower() for item in warning_records):
            raise RuntimeError(f"read-only tensor warning remains: {warning_records}")

        stats = bridge.ActionStats(read(ART / "action_stats_6101.json"))
        for origin in contract["backbones"]:
            with np.load(OUT / f"{origin}_validation_backbone_cache.npz") as cache:
                fmap = cache["maps"]
                state = cache["states"]
                target = stats.normalize(cache["labels"]).astype(np.float32)
            for kind in contract["readouts"]:
                guard()
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(contract["validation_readout_seed"])
                    readout = make_readout(kind).to("cuda").eval()
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(contract["validation_head_seed"])
                    head = bridge.build_head(266, read(ART / "head_config_6101.json")).to("cuda").eval()
                normal = torch.nn.LayerNorm(64, elementwise_affine=False, eps=1e-5).to("cuda").eval()
                losses = []
                t0 = time.perf_counter()
                with torch.inference_mode():
                    for start in range(0, len(fmap), 8):
                        end = min(start + 8, len(fmap))
                        x = torch.from_numpy(fmap[start:end]).to("cuda")
                        raw = readout(x.reshape(-1, 512, 7, 7))
                        normalized = normal(raw).reshape(end - start, 2, 128)
                        z = torch.cat([torch.from_numpy(state[start:end]).to("cuda"), normalized], dim=-1).flatten(1)
                        prediction = head(z)
                        losses.append(float(torch.nn.functional.smooth_l1_loss(prediction, torch.from_numpy(target[start:end]).to("cuda"), beta=.02)))
                validation.append({"origin": origin, "readout": kind, "windows": len(fmap), "images": len(fmap) * 4, "forward_only": True, "optimizer_updates": 0, "mean_batch_loss": sum(losses) / len(losses), "elapsed_s": time.perf_counter() - t0})
                del readout, head, normal
                torch.cuda.empty_cache()

        for kind in contract["readouts"]:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(contract["validation_readout_seed"])
                readout = make_readout(kind).cpu()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(contract["validation_head_seed"])
                head = bridge.build_head(266, read(ART / "head_config_6101.json")).cpu()
            optimizer = torch.optim.AdamW([*readout.parameters(), *head.parameters()], lr=3e-4)
            payload = {
                "schema": "synthetic-zero-state-checkpoint-fixture-v1",
                "synthetic_zero_state": True,
                "formal_resume_endpoint": False,
                "model": {"readout": readout.state_dict(), "head": head.state_dict()},
                "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "sampler": {"epoch": 0, "cursor": 0, "batch_plan_sha256": "synthetic-zero-state"},
            }
            buffer = io.BytesIO()
            torch.save(payload, buffer)
            path = OUT / f"checkpoint_fixture_{kind.lower()}.pt"
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(buffer.getvalue())
            os.replace(tmp, path)
            restored = torch.load(path, map_location="cpu", weights_only=False)
            required = {"model", "optimizer", "rng", "cuda_rng", "sampler"}
            if not required.issubset(restored):
                raise ValueError(f"checkpoint fixture missing fields: {kind}")
            checkpoints.append({"kind": kind, "path": path.name, "bytes": path.stat().st_size, "sha256": sha(path), "synthetic_zero_state": True, "roundtrip": True, "optimizer_state_entries": len(restored["optimizer"].get("state", {}))})
            del optimizer, readout, head

        for path, expected in contract["input_hashes_before"].items():
            if sha(path) != expected:
                raise ValueError(f"input drift after run: {path}")
        guard()
        result = {
            "status": "COMPLETE_FULL_CACHE_COST",
            "formal_training_started": False,
            "optimizer_updates": 0,
            "activity_s": time.monotonic() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "extraction": extraction,
            "validation": validation,
            "checkpoints": checkpoints,
            "warnings": warning_records,
            "read_only_boundary": {"copy_before_tensor": True, "non_writable_warning_count": sum("not writable" in item["message"].lower() for item in warning_records)},
            "input_hashes_unchanged": True,
            "persistent_output_bytes": sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file()),
            "max_wall_s": contract["max_wall_s"],
            "max_output_bytes": contract["max_output_bytes"],
            "new_physics": 0,
            "new_render": 0,
            "new_teacher_actions": 0,
            "new_roots": 0,
        }
        write_new(OUT / "FULL_CACHE_RESULT.json", result)
        print(json.dumps(result, ensure_ascii=False))
    except BaseException as error:
        write_new(OUT / "FULL_CACHE_FAILURE.json", {"status": "STOPPED_FULL_CACHE", "error_type": type(error).__name__, "error": str(error), "activity_s": time.monotonic() - started, "optimizer_updates": 0, "formal_training_started": False})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run"))
    args = parser.parse_args()
    prepare() if args.command == "prepare" else run()
