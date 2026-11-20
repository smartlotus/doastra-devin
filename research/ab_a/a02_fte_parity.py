"""Bounded cloud-only FTE serving comparison on an accepted A02 trace."""

from collections import deque
import hashlib
import importlib
import io
import json
from pathlib import Path
import random
import signal
import tarfile
from types import SimpleNamespace

from a02_cloud_native import CAMERAS, JOINTS, digest, write_json


SEEDS = (6101, 6102)
WINDOWS = ((0, 0), (0, 1), (0, 0), (0, 1))
FEATURE_ATOL = 1e-6
ACTION_ATOL_M = 1e-7
HEAD_FILES = {"features.json"} | {
    name for seed in SEEDS for name in (
        f"head_{seed}.safetensors", f"head_config_{seed}.json", f"action_stats_{seed}.json")
}
DEPENDENCIES = {
    "lerobot.policies.diffusion.modeling_diffusion", "lerobot.policies.utils",
    "lerobot.policies.factory", "research.skill_recovery.teacher_feature_bridge",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(path, proof):
    if path.stat().st_size != proof["bytes"] or digest(path) != proof["sha256"]:
        raise ValueError(f"Frozen input differs: {path.name}")


def read_trace(archive, accepted, manifest, expected_compute):
    """Verify the exact input archive and its two members before decoding arrays."""
    import numpy as np

    compute = accepted.get("compute", {})
    if (any(compute.get(key) != expected_compute[key] for key in ("run_id", "ref", "kernel_id", "version"))
            or accepted["archive"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or accepted.get("status") != "A02_NON_RESET_TEACHER_QUERY_PASS_ENGINEERING_ONLY"
            or accepted.get("automatic_replay") is not False):
        raise ValueError("The fully accepted native compute archive is required")
    check(archive, accepted["archive"])
    expected = {member["name"]: member for member in manifest}
    if len(manifest) != 2 or set(expected) != {"native_trace.npz", "AB_A_NATIVE_RESULT.json"}:
        raise ValueError("Unexpected native trace manifest")
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        if len(members) != len(expected) or {member.name for member in members} != set(expected):
            raise ValueError("Unexpected native trace archive inventory")
        bodies = {}
        for member in members:
            pin = expected[member.name]
            if not member.isfile() or member.size != pin["bytes"] or member.size > 8 * 1024**2:
                raise ValueError("Unexpected native trace member size")
            with stream.extractfile(member) as file:
                body = file.read()
            if hashlib.sha256(body).hexdigest() != pin["sha256"]:
                raise ValueError("Native trace member digest differs")
            bodies[member.name] = body
    if json.loads(bodies["AB_A_NATIVE_RESULT.json"]) != accepted["result"]:
        raise ValueError("The trace result differs from acceptance")
    with np.load(io.BytesIO(bodies["native_trace.npz"]), allow_pickle=False) as arrays:
        if set(arrays.files) != set(CAMERAS + JOINTS) | {"raw", "physical"}:
            raise ValueError("Unexpected native trace arrays")
        values = {key: arrays[key] for key in CAMERAS + JOINTS}
    for key in CAMERAS:
        if values[key].shape != (2, 224, 224, 3) or values[key].dtype != np.uint8:
            raise ValueError("Expected two raw RGB frames per camera")
    for key in JOINTS:
        if values[key].shape != (2,) or not np.isfinite(values[key]).all():
            raise ValueError("Expected two finite joint observations")
    return [{**{key: values[key][index].copy() for key in CAMERAS},
             **{key: float(values[key][index]) for key in JOINTS}} for index in (0, 1)]


def conditioning(model, processor, observation_window, features, device, queues):
    import torch
    from lerobot.policies.utils import build_inference_frame, populate_queues
    from lerobot.utils.constants import ACTION, OBS_IMAGES

    for frame in observation_window:
        raw = {**frame, **{key: frame[key].copy() for key in CAMERAS}}
        batch = dict(processor(build_inference_frame(observation=raw, ds_features=features, device=device)))
        batch.pop(ACTION, None)
        batch[OBS_IMAGES] = torch.stack([batch[key] for key in model.config.image_features], dim=-4)
        queues = populate_queues(queues, batch)
    inputs = {key: torch.stack(list(queue), dim=1) for key, queue in queues.items() if key != ACTION and queue}
    input_proof = {}
    for key, value in inputs.items():
        array = value.detach().cpu().contiguous().numpy()
        input_proof[key] = {"shape": list(array.shape), "dtype": str(array.dtype),
                            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel
    result = DiffusionModel._prepare_global_conditioning(model, inputs)
    if result.shape != (1, 266) or result.dtype != torch.float32 or not torch.isfinite(result).all():
        raise ValueError("Unexpected FTE conditioning")
    return result, input_proof


def compare(spec, teacher, heads, observations, output, bridge):
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy, DiffusionRgbEncoder
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.constants import OBS_IMAGES
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    device = torch.device(spec["device"])
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and device.index != 0):
        raise ValueError("Expected a fixed CPU or cuda:0 device")
    if device.type == "cuda" and torch.cuda.get_device_name(0) != spec["accelerator"]:
        raise ValueError("Unexpected FTE accelerator")
    config = PreTrainedConfig.from_pretrained(str(teacher), local_files_only=True)
    config.device = str(device)
    if (config.n_obs_steps != 2 or list(config.image_features) != [f"observation.images.{key}" for key in CAMERAS]
            or config.use_separate_rgb_encoder_per_camera):
        raise ValueError("Unexpected original G05 observation layout")
    features = read(heads / "features.json")
    if features != read(teacher / "info.json")["features"]:
        raise ValueError("Historical serving feature metadata differs from the teacher")
    prefix = "diffusion.rgb_encoder."
    with safe_open(str(teacher / "model.safetensors"), framework="pt", device="cpu") as weights:
        encoder_weights = {key[len(prefix):]: weights.get_tensor(key).contiguous()
                           for key in weights.keys() if key.startswith(prefix)}
    if not encoder_weights:
        raise ValueError("The original teacher has no matching encoder tensors")
    encoder_path = output / "encoder.safetensors"
    save_file(encoder_weights, str(encoder_path))
    with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
        reference = DiffusionPolicy.from_pretrained(str(teacher), config=config, local_files_only=True).eval().to(device)
        encoder = DiffusionRgbEncoder(config)
        encoder.load_state_dict(encoder_weights, strict=True)
        encoder = encoder.eval().to(device)
        models = {}
        stats = {}
        for seed in SEEDS:
            model = bridge.build_head(266, read(heads / f"head_config_{seed}.json"))
            model.load_state_dict(load_file(str(heads / f"head_{seed}.safetensors")), strict=True)
            models[seed] = model.eval().to(device)
            stats[seed] = bridge.ActionStats(read(heads / f"action_stats_{seed}.json"))
    standalone = SimpleNamespace(config=config, rgb_encoder=encoder)
    override = {"device_processor": {"device": str(device)}}
    ref_pre, _ = make_pre_post_processors(config, pretrained_path=str(teacher), preprocessor_overrides=override)
    standalone_pre, _ = make_pre_post_processors(config, pretrained_path=str(teacher), preprocessor_overrides=override)

    def rng():
        numpy_rng = np.random.get_state()
        return (random.getstate(), numpy_rng[0], numpy_rng[1].tobytes(), numpy_rng[2:],
                torch.get_rng_state().numpy().tobytes(),
                torch.cuda.get_rng_state(0).cpu().numpy().tobytes() if device.type == "cuda" else None)

    rows = []
    evidence = {}
    baseline_rng = rng()
    with torch.inference_mode():
        for index, window in enumerate(WINDOWS):
            if (output / "STOP").exists():
                raise RuntimeError("STOP applies to FTE parity")
            reference.reset()
            new_queues = {key: deque(maxlen=2) for key in config.input_features if key not in config.image_features}
            new_queues[OBS_IMAGES] = deque(maxlen=2)
            frames = tuple(observations[position] for position in window)
            ref, ref_proof = conditioning(reference.diffusion, ref_pre, frames, features, device, reference._queues)
            derived, proof = conditioning(standalone, standalone_pre, frames, features, device, new_queues)
            if ref_proof != proof:
                raise ValueError("Processed observation tensors differ")
            if not torch.allclose(ref, derived, rtol=0, atol=FEATURE_ATOL):
                raise ValueError("FTE conditioning exceeded the frozen tolerance")
            row = {"window": list(window), "processed_input": proof,
                   "feature_max_abs": float((ref - derived).abs().max()), "action_max_abs_m": {}}
            evidence[f"reference_conditioning_{index}"] = ref[0].cpu().numpy()
            evidence[f"standalone_conditioning_{index}"] = derived[0].cpu().numpy()
            for seed in SEEDS:
                pair = [stats[seed].unnormalize(models[seed](value)[0].cpu().numpy()) for value in (ref, derived)]
                if any(value.shape != (6, 2) or not np.isfinite(value).all() for value in pair):
                    raise ValueError("Unexpected FTE physical action shape or values")
                delta = float(np.max(np.abs(pair[0] - pair[1])))
                if delta > ACTION_ATOL_M:
                    raise ValueError("FTE physical action exceeded the frozen tolerance")
                row["action_max_abs_m"][str(seed)] = delta
                evidence[f"reference_action_{seed}_{index}"], evidence[f"standalone_action_{seed}_{index}"] = pair
            if rng() != baseline_rng:
                raise ValueError("A serving query advanced process RNG state")
            if index >= 2:
                if row["processed_input"] != rows[index - 2]["processed_input"]:
                    raise ValueError("Repeated observation preprocessing differs")
                for label in ("reference", "standalone"):
                    if not np.allclose(evidence[f"{label}_conditioning_{index}"],
                                       evidence[f"{label}_conditioning_{index - 2}"], rtol=0, atol=FEATURE_ATOL):
                        raise ValueError("Repeated FTE conditioning differs")
                    for seed in SEEDS:
                        if not np.allclose(evidence[f"{label}_action_{seed}_{index}"],
                                           evidence[f"{label}_action_{seed}_{index - 2}"], rtol=0, atol=ACTION_ATOL_M):
                            raise ValueError("Repeated FTE physical actions differ")
            rows.append(row)
    np.savez_compressed(output / "fte_parity_trace.npz", **evidence)
    return {"status": "A02_FTE_SERVING_PARITY_PASS_ENGINEERING_ONLY", "device": str(device),
            "torch": torch.__version__, "cuda": torch.version.cuda, "rows": rows,
            "encoder": {"bytes": encoder_path.stat().st_size, "sha256": digest(encoder_path)},
            "conditioning_forwards": 8, "head_forwards": 16, "model_constructions": 1,
            "encoder_constructions": 1, "denoising_queries": 0, "native_controls": 0,
            "resets": 0, "optimizer_steps": 0, "rng_unchanged": True}


def run(spec, teacher, heads, archive, output):
    """Verify source and input bytes, then run once inside Kaggle cloud scratch."""
    if not output.resolve().is_relative_to(Path("/kaggle/working")):
        raise ValueError("FTE parity requires the Kaggle cloud working directory")
    output.mkdir()
    write_json(output / "ATTEMPT.json", {"run_id": spec["run_id"], "automatic_replay": False})

    def deadline(*_):
        raise TimeoutError("The FTE parity budget expired")

    old_signal = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(600)
    try:
        files = spec["runtime_sources"]
        if set(files) != DEPENDENCIES:
            raise ValueError("Missing frozen cloud dependency sources")
        modules = {}
        for name, expected in files.items():
            module = importlib.import_module(name)
            if digest(Path(module.__file__)) != expected:
                raise ValueError(f"Cloud dependency source differs: {name}")
            modules[name] = module
        check(teacher / "AB_A_INPUT_MANIFEST.json", spec["teacher_manifest"])
        teacher_pins = read(teacher / "AB_A_INPUT_MANIFEST.json")["files"]
        for row in teacher_pins:
            if Path(row["path"]).name != row["path"]:
                raise ValueError("Unexpected teacher member path")
            check(teacher / row["path"], row)
        check(heads / "AB_A_FTE_MANIFEST.json", spec["head_manifest"])
        pins = read(heads / "AB_A_FTE_MANIFEST.json")
        teacher_model = next(row for row in teacher_pins if row["path"] == "model.safetensors")
        if (set(pins["files"]) != HEAD_FILES or pins["teacher"]["sha256"] != teacher_model["sha256"]
                or teacher_model["sha256"] != spec["accepted_compute"]["result"]["teacher_sha256"]):
            raise ValueError("FTE head inventory or teacher identity differs")
        for name, proof in pins["files"].items():
            check(heads / name, proof)
        observations = read_trace(archive, spec["accepted_compute"], spec["trace_manifest"], spec["expected_compute"])
        receipt = compare(spec, teacher, heads, observations, output,
                          modules["research.skill_recovery.teacher_feature_bridge"])
        receipt.update(run_id=spec["run_id"], runtime_sources=files, head_manifest=spec["head_manifest"],
                       compute=spec["accepted_compute"]["compute"],
                       input_archive=spec["accepted_compute"]["archive"], automatic_replay=False, a03_open=False)
        write_json(output / "AB_A_FTE_PARITY.json", receipt)
        return receipt
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_signal)


def cloud_job(spec, source_root):
    """Restore the pinned training runtime and archive parity evidence in Kaggle."""
    import os
    import subprocess
    import tempfile

    from a02_cloud_native import exact_file
    from act_drive_transport import make_archive
    from environment import prepare

    inputs = Path("/kaggle/input")
    work = Path("/kaggle/working")
    teacher = exact_file(inputs, "AB_A_INPUT_MANIFEST.json", spec["teacher_manifest"]["sha256"]).parent
    heads = exact_file(inputs, "AB_A_FTE_MANIFEST.json", spec["head_manifest"]["sha256"]).parent
    environment = exact_file(inputs, "manifest.json", spec["environment_sha256"]).parent
    archive_proof = spec["accepted_compute"]["archive"]
    archive = exact_file(inputs, archive_proof["name"], archive_proof["sha256"])
    evidence = work / spec["run_id"]
    if evidence.exists() or (work / "STOP").exists():
        raise FileExistsError("Reconcile the exact FTE attempt before starting")
    with tempfile.TemporaryDirectory(prefix="ab-a-fte-runtime-") as folder:
        scratch = Path(folder)
        config = scratch / "SPEC.json"
        write_json(config, spec)
        python = prepare(environment, scratch / "environment", spec["environment_sha256"], {
            "versions": spec["versions"],
            "lerobot_source_hashes": {name.removeprefix("lerobot.").replace(".", "/") + ".py": expected
                for name, expected in spec["runtime_sources"].items() if name.startswith("lerobot.")},
        })
        code = ("import sys,json;from pathlib import Path;sys.path.insert(0,sys.argv[1]);"
                "from a02_fte_parity import run;"
                "spec,teacher,heads,archive,output=map(Path,sys.argv[2:]);"
                "run(json.loads(spec.read_bytes()),teacher,heads,archive,output)")
        env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
        subprocess.run([str(python), "-I", "-B", "-c", code, *map(str, (source_root, config, teacher, heads,
                       archive, evidence))], check=True, timeout=630, env=env)
    target = work / (spec["run_id"] + ".tar.gz")
    manifest = make_archive(evidence, target)
    sha = digest(target)
    final = work / f"doastra_{spec['run_id']}_{sha[:16]}.tar.gz"
    target.rename(final)
    write_json(work / "AB_A_FTE_ARCHIVE_RECEIPT.json", {
        "status": "FTE_SERVING_COMPUTED_AWAITING_DRIVE", "run_id": spec["run_id"],
        "archive": {"name": final.name, "bytes": final.stat().st_size, "sha256": sha, "files": manifest},
        "automatic_replay": False,
    })
    write_json(work / "AB_A_FTE_PARITY.json", read(evidence / "AB_A_FTE_PARITY.json"))
