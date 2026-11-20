"""Read existing historical RGB sources and bind the approved bottleneck inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import time

import numpy as np


def proof(path):
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    return dict(bytes=path.stat().st_size, sha256=digest)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(project):
    started = time.monotonic()
    bridge = project / "runs/fte_bridge_20261007"
    teacher = project / "runs/rbc_teacher_rollouts_20261006"
    identity_path = project / ".runtime/ops_ab_b/reports/ab_b/B00/INPUT_IDENTITY.json"
    identity = json.loads(identity_path.read_bytes())
    split_path = bridge / "FTE_SPLIT.json"
    receipt_path = teacher / "TEACHER_ROLLOUT_RECEIPT.json"
    manifest_path = bridge / "FEATURES_MANIFEST.json"
    split = json.loads(split_path.read_bytes())
    receipt = json.loads(receipt_path.read_bytes())
    manifest = json.loads(manifest_path.read_bytes())["episodes"]
    require(proof(receipt_path)["sha256"] == identity["dataset"]["teacher_receipt_sha256"]
            == split["source_receipt_sha256"], "teacher receipt identity changed")
    require(proof(manifest_path)["sha256"] == identity["inputs"]["feature_manifest_sha256"],
            "historical feature manifest changed")
    qualified = {row["episode_id"]: row for row in receipt["qualified_rows"]}
    expected_caches = {row["ancestor"]: row["cache_sha256"]
                       for row in identity["dataset"]["historical_train_and_diagnostic"]}
    episodes, counts = [], Counter()
    seen = set()
    for partition in ("train", "validation"):
        for row in split[partition]:
            episode = row["episode_id"]
            require(episode not in seen and episode in qualified, "overlapping or unknown historical root")
            seen.add(episode)
            original = qualified[episode]
            require(original["success"] and original["valid"] and not original["initial_success"],
                    "unqualified teacher execution source")
            require(all(row[key] == original[key] for key in ("steps", "reset_seed", "condition")),
                    "historical root metadata differs")
            folder = (teacher / "material" / episode).resolve(strict=True)
            require(folder.is_relative_to(project), "historical material resolves outside the project")
            cache_path = folder / "cache.json"
            cache = json.loads(cache_path.read_bytes())
            source = proof(folder / "episode.npz")
            require(source["sha256"] == cache["source"], "original compressed episode changed")
            members = {}
            for name in ("cam_top.npy", "cam_side.npy", "joint_state.npy", "action_xy.npy"):
                path = folder / name
                actual = proof(path)
                require(actual["sha256"] == cache["files"][name], "historical material byte digest differs")
                members[name] = actual
                counts["source_material_bytes"] += actual["bytes"]
            n = row["steps"]
            windows = n // 6
            frame_indices = sorted({i for anchor in range(0, windows * 6, 6) for i in (max(0, anchor - 1), anchor)})
            arrays = {name: np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                      for name in ("cam_top", "cam_side", "joint_state", "action_xy")}
            selected = {}
            for camera in ("cam_top", "cam_side"):
                frames = arrays[camera]
                require(frames.shape == (n + 1, 224, 224, 3) and frames.dtype == np.uint8, "RGB ABI changed")
                digest = sha256()
                for index in frame_indices:
                    digest.update(np.ascontiguousarray(frames[index]).tobytes())
                selected[camera] = dict(shape=list(frames.shape), dtype=str(frames.dtype),
                                        selected_frame_bytes=len(frame_indices) * 224 * 224 * 3,
                                        selected_frame_sha256=digest.hexdigest())
            require(arrays["joint_state"].shape == (n + 1, 5) and np.isfinite(arrays["joint_state"]).all(),
                    "joint ABI changed")
            require(arrays["action_xy"].shape in ((n, 2), (n + 1, 2)) and np.isfinite(arrays["action_xy"]).all(),
                    "physical action ABI changed")
            feature_path = bridge / manifest[episode]["file"]
            feature = proof(feature_path)
            require(feature["sha256"] == expected_caches[episode] == manifest[episode]["sha256"],
                    "historical feature bytes differ")
            with np.load(feature_path, allow_pickle=False) as payload:
                labels = np.asarray(arrays["action_xy"][:windows * 6], dtype=np.float32).reshape(windows, 6, 2)
                require(np.array_equal(payload["labels"], labels)
                        and np.array_equal(payload["anchors"], np.arange(windows) * 6)
                        and payload["z"].shape == (windows, 266), "H6 windows or executed labels differ")
                label_sha = sha256(labels.tobytes()).hexdigest()
            episodes.append(dict(ancestor=episode, partition=partition, reset_seed=row["reset_seed"],
                                 steps=n, h6_windows=windows, relative_material=folder.relative_to(project).as_posix(),
                                 source_episode=source, cache_metadata=proof(cache_path), members=members,
                                 feature_cache=dict(path=feature_path.relative_to(project).as_posix(), **feature),
                                 executed_h6_label_sha256=label_sha, selected_frame_indices=frame_indices,
                                 selected_cameras=selected))
            counts[partition + "_roots"] += 1
            counts[partition + "_h6_windows"] += windows
            counts[partition + "_frames_per_camera"] += len(frame_indices)
            counts["original_compressed_episode_bytes"] += source["bytes"]
            counts["selected_RGB_bytes"] += sum(v["selected_frame_bytes"] for v in selected.values())
            print(f"Verified {partition} root {episode[:12]}, {windows} H6 windows", flush=True)
    require((counts["train_roots"], counts["validation_roots"], counts["train_h6_windows"],
             counts["validation_h6_windows"]) == (24, 4, 945, 223), "historical partition size changed")
    require(seen == set(qualified) == set(manifest), "historical ancestor inventory differs")
    return dict(schema="ab-b-bottleneck-historical-input-bytes-v1", status="HISTORICAL_RGB_INPUT_BYTES_VERIFIED",
                observed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
                teacher_receipt=dict(path=receipt_path.relative_to(project).as_posix(), **proof(receipt_path)),
                split=dict(path=split_path.relative_to(project).as_posix(), **proof(split_path)),
                action_stats=dict(path=(bridge / "ACTION_STATS.json").relative_to(project).as_posix(),
                                  **proof(bridge / "ACTION_STATS.json")), counts=dict(counts), episodes=episodes,
                new_controls=0, new_model_calls=0, new_optimizer_updates=0,
                cloud_input_package="NOT_CREATED", teacher_historical_pretraining="UNKNOWN",
                next_step="Build the private input package from existing compressed episode sources in the cloud, then qualify exact GPU conditions and zero-adapter parity.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "input audit already exists")
    result = audit(args.project.resolve(strict=True))
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["counts"], indent=2))
