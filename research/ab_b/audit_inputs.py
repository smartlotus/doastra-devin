"""Read-only identity checks for the original SO100 FTE and G05 artifacts."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np


P1 = Path("plans/20261008_p1_closeout/CONTRACT.json")
G05 = Path("reports/deployment_direction_20261003/G05_PROTOCOL.json")
DRIVE = Path("reports/ab_a/A02/DRIVE_ARCHIVE_TEACHER_001.json")
BRIDGE = Path("runs/fte_bridge_20261007")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local_id(root, path):
    return path.relative_to(root).as_posix()


def audit(root):
    contract = read(root / P1)
    keys = {Path(p).as_posix().casefold(): v for p, v in contract["inputs"].items()}

    def expected(path):
        value = keys[path.as_posix().casefold()]
        return value["sha256"] if isinstance(value, dict) else value

    identities = []
    for checkpoint in map(Path, contract["fte_checkpoints"]):
        folder = checkpoint.parent.parent
        for file in (checkpoint, *(folder / name for name in ("BRIDGE_CONFIG.json", "ACTION_STATS.json", "FTE_SPLIT.json"))):
            found = digest(file)
            require(found == expected(file), f"{file.name}: historical P1 hash mismatch")
            identities.append({"path": local_id(root, file), "sha256": found, "bytes": file.stat().st_size})
    receipt = Path(contract["receipt"])
    require(digest(receipt) == expected(receipt), "source teacher receipt hash mismatch")
    source_rows = read(receipt)
    manifest_file = root / BRIDGE / "FEATURES_MANIFEST.json"
    require(digest(manifest_file) == expected(manifest_file), "FTE feature manifest drift")
    features = read(manifest_file)["episodes"]
    split_file = root / BRIDGE / "FTE_SPLIT.json"
    split = read(split_file)
    require(split["source_receipt_sha256"] == digest(receipt), "split has different teacher source")
    lineage, windows, controls = [], Counter(), Counter()
    ancestry = sha256()
    actual_ids, actual_seeds = set(), set()
    qualified_rows = {r["episode_id"]: r for r in source_rows["qualified_rows"]}
    for name in ("train", "validation"):
        for row in split[name]:
            eid, n = row["episode_id"], row["steps"]
            require(eid not in actual_ids and row["reset_seed"] not in actual_seeds, "overlapping ancestor")
            actual_ids.add(eid)
            actual_seeds.add(row["reset_seed"])
            original, cache = qualified_rows[eid], features[eid]
            require(original["success"] and original["valid"] and not original["initial_success"], "unqualified source")
            for field in ("steps", "reset_seed", "condition"):
                require(row[field] == cache[field] == original[field], f"{eid}: {field} drift")
            cache_file = root / BRIDGE / cache["file"]
            cache_sha = digest(cache_file)
            require(cache_sha == cache["sha256"] == expected(cache_file), f"{eid}: cache digest")
            require(cache["split"] == name and cache["feature_dim"] == 266, f"{eid}: cache ABI")
            # Camera arrays are mmap'd: verifies sizes and shape, not all RGB byte content.
            mat = receipt.parent / "material" / eid
            top, side, joint, actions = (
                np.load(mat / f"{k}.npy", mmap_mode="r", allow_pickle=False)
                for k in ("cam_top", "cam_side", "joint_state", "action_xy")
            )
            require(top.shape == side.shape == (n + 1, 224, 224, 3), f"{eid}: camera shape")
            require(top.dtype == side.dtype == np.uint8, f"{eid}: camera dtype")
            require(joint.shape == (n + 1, 5) and np.isfinite(joint).all(), f"{eid}: joint shape/values")
            require(actions.shape in {(n, 2), (n + 1, 2)} and np.isfinite(actions).all(), f"{eid}: actions")
            if len(actions) == n + 1:
                require(np.array_equal(actions[-1], actions[-2]), f"{eid}: terminal pseudo-action")
            with np.load(cache_file, allow_pickle=False) as payload:
                # Historical cache stores rows of six physically executed actions.
                labels = payload["labels"]
                count = n // 6
                require(cache["windows"] == count, f"{eid}: window count")
                require(np.array_equal(payload["anchors"], np.arange(count) * 6)
                        and payload["z"].shape == (count, 266) and np.isfinite(payload["z"]).all(),
                        f"{eid}: anchor or cached feature drift")
                require(np.array_equal(labels, np.asarray(actions[:6 * count], dtype=np.float32).reshape(count, 6, 2)),
                        f"{eid}: executed labels differ from cache")
            windows[name] += count
            controls[name] += n
            ancestry.update(bytes.fromhex(eid))
            ancestry.update(bytes.fromhex(cache_sha))
            lineage.append({"ancestor": eid, "split": name, "historical_seed": row["reset_seed"],
                            "condition": row["condition"], "executed_controls": n,
                            "h6_windows": count, "cache_sha256": cache_sha})
    require(actual_ids == set(features) == set(qualified_rows), "different root sets")
    g05 = read(root / G05)["teacher"]
    archive = read(root / DRIVE)
    cloud = {Path(row["archive_name"]).name: row for row in archive["manifest"]["files"]}
    require(archive["status"] == "DRIVE_ARCHIVE_FULL_SHA_COMMITTED" and
            archive["uploaded"]["provider_readback"] == "FULL_BYTE_SHA256_PASS", "no original readback")
    require(set(cloud) == set(g05["files"]), "teacher archive member set differs from G05")
    teacher_members = {}
    for name, pin in g05["files"].items():
        require(all(cloud[name][k] == pin[k] for k in ("bytes", "sha256")), f"{name}: G05/cloud identity drift")
        original = Path(g05["weights_path"]).parent / name
        local = "ABSENT_AT_HISTORICAL_PATH"
        if original.is_file():
            require(digest(original) == pin["sha256"], f"{name}: local teacher bytes differ")
            local = "HASH_VERIFIED"
        teacher_members[name] = {**pin, "local": local}
    return {
        "status": "ARCHIVED_FTE_INPUT_IDENTITY_VERIFIED_WITH_RUNTIME_GAPS",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"p1_contract_sha256": digest(root / P1), "teacher_protocol_sha256": digest(root / G05),
                   "bridge_artifacts": identities, "feature_manifest_sha256": digest(manifest_file)},
        "dataset": {"teacher_receipt": local_id(root, receipt), "teacher_receipt_sha256": digest(receipt),
                    "original_attempts": len(source_rows["rows"]), "qualified_roots": len(lineage),
                    "historical_train_and_diagnostic": lineage, "ancestry_sha256": ancestry.hexdigest(),
                    "windows": dict(windows), "executed_controls": dict(controls),
                    "material_check": "shape/dtype, joint/action finite, terminal padding, exact H6 executed labels; no full RGB byte rehash",
                    "blind_confirm_roots_admitted": 0, "teacher_historical_pretraining": "UNKNOWN"},
        "teacher": {"archive_receipt": DRIVE.as_posix(), "archive_sha256": archive["uploaded"]["sha256"],
                    "historical_cloud_readback": "PASS", "current_B_runtime_mount": "NOT_EXECUTED",
                    "members": teacher_members},
        "new_controls": 0, "new_policy_queries": 0, "new_training_updates": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.project_root.resolve(strict=True)), indent=2))


if __name__ == "__main__":
    main()
