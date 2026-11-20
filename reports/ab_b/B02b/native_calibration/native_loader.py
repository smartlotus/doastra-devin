"""Load only the four predeclared SHA-pinned calibration checkpoints."""
from hashlib import sha256
import io
from pathlib import Path
import tarfile

import numpy as np
import torch


def require(value, message):
    if not value:
        raise ValueError(message)


def proof(body):
    return dict(bytes=len(body), sha256=sha256(body).hexdigest())


def no_elapsed(value):
    if isinstance(value, dict):
        return {k: no_elapsed(v) for k, v in value.items() if k != "elapsed_seconds"}
    if isinstance(value, list):
        return [no_elapsed(v) for v in value]
    return value


def validate_roster(manifest, input_sha):
    sources = manifest["sources"]
    models = [m for s in sources for m in s["models"]]
    require(len(sources) == 3 and len(models) == 4 and len({m["id"] for m in models}) == 4,
            "three archives and four unique endpoints required")
    require({(m["seed"], m["role"]) for m in models} ==
            {(s, r) for s in (954111001, 954111002) for r in ("parent", "candidate")},
            "original two-seed parent/candidate roster differs")
    for source in sources:
        for model in source["models"]:
            binding = model["expected_binding"]
            identity = binding["identity"]
            require(model["arm"] == "FTE256" and identity["contract_id"] == source["source_contract_id"]
                    and identity["input_sha256"] == input_sha and identity["seed"] == model["seed"]
                    and identity["arm"] == model["arm"], "model source identity differs")
            if model["role"] == "parent":
                require(model["checkpoint_schema"] == "ab-b-bottleneck-training-v1"
                        and binding["total_updates"] == 1000 and binding["lr"] == 3e-4,
                        "original parent dose/rate differs")
            else:
                parent = next(m for m in models if m["seed"] == model["seed"] and m["role"] == "parent")
                require(model["checkpoint_schema"] == "ab-b-lr-child-training-v1"
                        and binding["parent_binding"] == parent["expected_binding"]
                        and binding["parent_step"] == 1000 and binding["total_additional_updates"] == 500
                        and binding["lr"] == 3e-5
                        and identity["parent_checkpoint_proof"] == parent["checkpoint"]
                        and identity["parent_source_contract_id"] == parent["expected_binding"]["identity"]["contract_id"],
                        "fixed lower-rate child/parent link differs")
    return models


def validate_payload(payload, model):
    require(payload["schema"] == model["checkpoint_schema"]
            and payload["binding"] == model["expected_binding"]
            and payload["frozen_fingerprint"] == model["frozen_fingerprint"],
            "pinned checkpoint payload binding differs")
    if model["role"] == "parent":
        require(payload["step"] == 1000 and payload["presentations"] == 16000,
                "parent endpoint is not the fixed1000 checkpoint")
    else:
        require(payload["step"] == payload["child_step"] == 500
                and payload["cumulative_step"] == 1500 and payload["presentations"] == 24000
                and payload["additional_presentations"] == 8000,
                "child endpoint is not the fixed1500 checkpoint")


def checkpoint_body(source, model, input_root, guard):
    from .bottleneck_cloud import file_proof
    archive = source["archive"]
    matches = []
    for path in Path(input_root).rglob(archive["name"]):
        guard()
        if path.stat().st_size == archive["bytes"] and file_proof(path) == {k: archive[k] for k in ("bytes", "sha256")}:
            matches.append(path)
    require(len(matches) == 1, "exact source archive is missing or ambiguous")
    inventory = {m["path"]: m for m in archive["members"]}
    require(len(inventory) == len(archive["members"]) and model["checkpoint_member"] in inventory,
            "source member inventory differs")
    with tarfile.open(matches[0], "r:") as tar:
        members = tar.getmembers()
        require(len(members) == len(inventory) and {m.name for m in members} == set(inventory)
                and all(m.isfile() and m.size == inventory[m.name]["bytes"] for m in members),
                "source tar inventory differs")
        body = tar.extractfile(model["checkpoint_member"]).read()
    require(proof(body) == model["checkpoint"] ==
            {k: inventory[model["checkpoint_member"]][k] for k in ("bytes", "sha256")},
            "checkpoint member bytes differ")
    return body


def load_model(reference, source, model, input_root, output, guard):
    from .bottleneck_model import BottleneckModel
    from .bottleneck_training import restore_trainable, frozen_fingerprint
    body = checkpoint_body(source, model, input_root, guard)
    payload = torch.load(io.BytesIO(body), map_location="cpu", weights_only=False)
    validate_payload(payload, model)
    loaded = BottleneckModel(reference, model["arm"], model["seed"])
    restore_trainable(loaded, payload)
    require(frozen_fingerprint(loaded) == model["frozen_fingerprint"], "frozen model differs after restore")
    loaded.requires_grad_(False).eval()
    path = output / (model["id"] + "_CHECKPOINT.pt")
    with path.open("xb") as stream:
        stream.write(body)
    return loaded, dict(endpoint_id=model["id"], source_contract_id=source["source_contract_id"],
                        checkpoint=dict(path=path.name, **proof(body)), checkpoint_schema=payload["schema"],
                        binding=payload["binding"], frozen_fingerprint=payload["frozen_fingerprint"],
                        optimizer_updates=0)


def cached_parity(model, data, frames, ledger):
    with torch.inference_mode():
        pred = model.forward_cached(data["features"][:1], data["states"][:1])
        cached = ((pred + 1) / 2 * model.span + model.minimum)[0].cpu().numpy()
    ledger.reserve("historical batch1 image/joint serving parity", fte_queries=1)
    served = model.chunk(frames)
    ledger.finish()
    require(cached.dtype == served.dtype == np.float32 and cached.shape == served.shape == (6, 2)
            and np.array_equal(cached, served), "batch1 cached/image-joint serving parity differs")
    return dict(batch_size=1, source="historical_frames", cached_parity_windows=1,
                cached_action_sha256=sha256(cached.tobytes()).hexdigest(),
                serving_action_sha256=sha256(served.tobytes()).hexdigest(),
                max_abs_action_difference_m=float(np.max(np.abs(cached-served))))
