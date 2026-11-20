"""Small real-input extraction and pinned metadata; never downloads model weights."""
from pathlib import Path
import argparse
import json
import urllib.request
import numpy as np
from .core import CAMERAS, read, sha, write

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "plans/pi0_min_train_20261021"
REPORT = ROOT / "reports/pi0_min_train_20261021"


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def bind():
    base = get_json("https://huggingface.co/api/models/lerobot/pi0_base?blobs=true")
    token = get_json("https://huggingface.co/api/models/google/paligemma-3b-pt-224?blobs=true")
    if base["sha"] != "6e245399ad403ccf02b8112b73cfdc2633068f38" or token["sha"] != "35e4f46485b4d07967e7e9935bc3786aad50687c":
        raise ValueError("Remote revision differs; no floating latest binding")
    weight = next(s for s in base["siblings"] if s["rfilename"] == "model.safetensors")
    lock = dict(base_repo=base["id"], base_revision=base["sha"], weight_bytes=weight["size"],
                weight_sha256=weight["lfs"]["sha256"], tokenizer_repo=token["id"],
                tokenizer_revision=token["sha"], tokenizer_gated=token["gated"],
                tokenizer_files=[s for s in token["siblings"] if s["rfilename"] in
                    ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")])
    write(PLAN / "ASSET_REVISIONS.json", lock)
    url = f'https://huggingface.co/{base["id"]}/resolve/{base["sha"]}/config.json'
    write(PLAN / "base/config.json", get_json(url))
    write(REPORT / "HF_METADATA.json", {"base": base, "tokenizer": token})


def extract(source, output):
    source, output = Path(source), Path(output)
    m = read(source / "manifest.json")
    if m["contract_id"] != "64496992ae6f09fe57cf4632f3d43630f73f2671151ab1f09e84d0497fb239f0":
        raise ValueError("Expected previously audited root2036103000 diagnostic source")
    for asset in m["assets"]:
        if sha(source / asset["relative_path"]) != asset["sha256"]:
            raise ValueError("Source array identity mismatch")
    row = m["episodes"][0]
    if row["id"] != "2036103000" or row["status"] != "QUALIFIED" or row["steps"] != 113:
        raise ValueError("Expected source's actual qualification")
    arrays = {k: np.load(source / v, mmap_mode="r", allow_pickle=False) for k, v in row["arrays"].items()}
    times = np.load(source / "episodes/2036103000/time.npy", allow_pickle=False)
    if times.shape != (114,) or not np.allclose(np.diff(times), .1, rtol=0, atol=1e-9):
        raise ValueError("10Hz original timestamps not established")
    anchors = [0, 56, 112]
    ix = np.asarray(anchors)[:, None] + np.arange(16)[None, :]
    pad = ix >= 113
    data = {CAMERAS[i]: np.asarray(arrays[c][anchors]) for i, c in enumerate(("cam_top", "cam_side"))}
    data.update({"observation.state": np.asarray(arrays["joint_state"][anchors]),
        "action": np.asarray(arrays["action_xy"][np.minimum(ix, 112)]), "action_is_pad": pad})
    stats = {}
    for key, value in (("state", arrays["joint_state"][:-1]), ("action", arrays["action_xy"])):
        value = np.asarray(value, np.float64)
        stats[key] = {"mean": value.mean(0).tolist(), "std": np.maximum(value.std(0), 1e-6).tolist()}
        if stats[key] != m["stats"][key]:
            raise ValueError("Unpadded per-root statistics differ")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "batch.npz", **data)
    write(output / "INPUT.json", dict(schema="pi0.real.engineering.input.v1", source_root=2036103000,
        source_manifest_sha256=sha(source / "manifest.json"), source_contract=row["source_contract"],
        source_assets=m["assets"], anchors=anchors, executed_actions=113,
        valid_counts=(~pad).sum(1).tolist(), batch_sha256=sha(output / "batch.npz"),
        stats=stats, statistics_scope="ONE_REAL_ROOT_ENGINEERING_ONLY_NOT_BASE24_OR_FAIR_MODEL_COMPARISON",
        observation="time_t_pre_action_two_RGB224_plus_five_joint_angles_radians",
        action="two_absolute_XY_targets_meters_label_shift0", control_dt_s=.1,
        new_independent_data=0, formal_training=False))
    print(json.dumps({"output": str(output), "bytes": (output / "batch.npz").stat().st_size,
                      "anchors": anchors, "valid_counts": (~pad).sum(1).tolist()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("bind")
    e = sub.add_parser("extract")
    e.add_argument("--source", required=True)
    e.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "bind": bind()
    else: extract(args.source, args.output)
