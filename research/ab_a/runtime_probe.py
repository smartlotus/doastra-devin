"""Verify the A02 local CPU imports and G05 processor arithmetic offline."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
ENCODER_SHA = "3692491e0306bb505465c4ac76de3cce6e4a0ff5cd900b26b4c4c1e3ab7261a4"
MODULES = (
    "torch", "torchvision", "diffusers", "gymnasium", "mujoco",
    "lerobot.policies.diffusion.modeling_diffusion", "lerobot.policies.factory",
    "lerobot.policies.utils", "lerobot.datasets.lerobot_dataset", "env_gym_ee",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_file(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Input bytes changed: {path}")
    return actual


def prepare_local_imports():
    wheels = ROOT / ".runtime/kaggle_adapter_20261024/act_time_packet_bound024/runtime_wheels"
    vendor = ROOT / "research/b1_second_task_20261028/smol_native042/_vendor"
    source_audit = read_json(ROOT / "reports/ab_a/A02/LOCAL_PUSHT_INPUTS.json")
    members = source_audit["files"]
    native, = (row for row in members if row["path"].endswith("/env_gym_ee.py"))
    helper, = (row for row in members if row["path"].endswith("/src/helper.py"))
    info, = (row for row in members if row["path"].endswith("/meta/info.json"))
    native_path = ROOT / native["local_path"]
    for row in (native, helper, info):
        verify_file(ROOT / row["local_path"], row["sha256"])
    verify_file(vendor / "lerobot/policies/diffusion/modeling_diffusion.py", ENCODER_SHA)

    paths = (
        vendor, ROOT / ".runtime/smol_install078/site_extra", ROOT / ".runtime/smol_install077/site",
        wheels / "gymnasium-1.4.0-py3-none-any.whl", wheels / "jsonlines-4.0.0-py3-none-any.whl",
        native_path.parent,
    )
    if not all(path.exists() for path in paths):
        raise FileNotFoundError("Local A02 import candidate is incomplete")

    temp = ROOT / ".runtime/ab_a_runtime001/temp"
    temp.mkdir(parents=True, exist_ok=True)
    for name in (
        "HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TORCH_HOME", "XDG_CACHE_HOME",
        "MPLCONFIGDIR", "TORCH_EXTENSIONS_DIR", "NUMBA_CACHE_DIR", "CUDA_CACHE_PATH",
    ):
        os.environ[name] = str(temp.parent / name.lower())
    for name in ("TEMP", "TMP", "TMPDIR"):
        os.environ[name] = str(temp)
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        DISABLE_TELEMETRY="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )

    def deny_network(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
            raise RuntimeError("A02 import and processor probe is offline")

    sys.addaudithook(deny_network)
    sys.path[:0] = [*(str(path) for path in paths), str(ROOT)]
    return paths, ROOT / info["local_path"]


def check_processors(bundle, info_path):
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.utils import build_inference_frame
    from safetensors.torch import load_file
    from research.ab_a.proposals import CAMERAS, JOINTS, ObservationWindow, PolicyFrame

    pins = read_json(ROOT / "reports/deployment_direction_20261003/G05_PROTOCOL.json")["teacher"]["files"]
    processor_names = ("config.json", *(name for name in pins if name.startswith("policy_")))
    hashes = {name: verify_file(bundle / name, pins[name]["sha256"]) for name in processor_names}
    config = PreTrainedConfig.from_pretrained(str(bundle), local_files_only=True, cli_overrides=["--device=cpu"])
    if (config.n_obs_steps, config.horizon, config.n_action_steps) != (2, 16, 6):
        raise ValueError("G05 temporal dimensions changed")
    pre, post = make_pre_post_processors(
        config, pretrained_path=str(bundle),
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    stats = load_file(str(bundle / "policy_preprocessor_step_3_normalizer_processor.safetensors"))
    features = read_json(info_path)["features"]
    rng = np.random.default_rng(7)
    observed = {
        **{camera: rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for camera in CAMERAS},
        **dict(zip(JOINTS, (0.11, -0.23, 0.34, 0.05, -0.07), strict=True)),
    }
    first = PolicyFrame.capture(0, observed)
    window = ObservationWindow(first, first)
    raw = window.current.model_observation()
    actual = pre(build_inference_frame(raw, device=torch.device("cpu"), ds_features=features))
    errors = {}
    for camera in CAMERAS:
        key = "observation.images." + camera
        value = torch.from_numpy(observed[camera].transpose(2, 0, 1)).float() / 255.0
        reference = (value - stats[key + ".mean"]) / (stats[key + ".std"] + 1e-8)
        torch.testing.assert_close(actual[key], reference.unsqueeze(0), rtol=0, atol=0)
        errors[key] = float((actual[key][0] - reference).abs().max())
    key = "observation.state"
    minimum, maximum = (stats[f"{key}.{suffix}"] for suffix in ("min", "max"))
    width = maximum - minimum
    width = torch.where(width == 0, torch.full_like(width, 1e-8), width)
    state = torch.tensor([observed[joint] for joint in JOINTS], dtype=torch.float32)
    reference = 2 * (state - minimum) / width - 1
    torch.testing.assert_close(actual[key], reference.unsqueeze(0), rtol=0, atol=0)
    errors[key] = float((actual[key][0] - reference).abs().max())
    normalized = torch.tensor([[[-1.0, 1.0], [0.0, 0.0], [1.0, -1.0]]], dtype=torch.float32)
    reference = (normalized + 1) / 2 * (stats["action.max"] - stats["action.min"]) + stats["action.min"]
    physical = post(normalized)
    torch.testing.assert_close(physical, reference, rtol=0, atol=0)
    errors["action"] = float((physical - reference).abs().max())
    return {"processor_hashes": hashes, "max_abs_error": errors, "observation_sha256": window.observation_sha256}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "reports/ab_a/A02") or output.exists():
        parser.error("Output must be a new file under reports/ab_a/A02")
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error("Use python -I -B")
    bundle = args.teacher_root.resolve(strict=True)
    if bundle.is_relative_to((ROOT.parent / "doastra").resolve()):
        parser.error("The doastra checkout is outside the permitted read scope")
    record = {
        "schema": "ab-a-a02-runtime-probe-v1",
        "observed_at": datetime.now().astimezone().isoformat(),
        "python": sys.executable,
        "python_sha256": digest(Path(sys.executable)),
        "teacher_root": str(bundle),
        "model_constructions": 0,
        "model_queries": 0,
        "native_controls": 0,
        "imports": {},
    }
    try:
        paths, info = prepare_local_imports()
        record["import_paths"] = [str(path.relative_to(ROOT)) for path in paths]
        record["wheel_sha256"] = {path.name: digest(path) for path in paths if path.suffix == ".whl"}
        for name in MODULES:
            module = importlib.import_module(name)
            file = Path(module.__file__)
            record["imports"][name] = {
                "path": str(file), "version": getattr(module, "__version__", None),
                "sha256": digest(file) if file.is_file() else None,
            }
        record["processor_parity"] = check_processors(bundle, info)
        record["status"] = "PROCESSOR_PARITY_PASS_CPU_ONLY"
    except Exception as error:
        record.update(status="RUNTIME_PROBE_FAILED", error=str(error), traceback=traceback.format_exc())
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(record["status"])
    return 0 if record["status"] == "PROCESSOR_PARITY_PASS_CPU_ONLY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
