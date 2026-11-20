"""Native entry for one admitted conditional feasibility root."""
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from matched_worker import archive_member, load_cache, mounted_archive
from .bottleneck_cloud import file_proof
from .native_calibration_worker import NativeLedger
from .native_policy import FTE6
from .pilot_matrix import LIMITS, SEEDS, run_one_root, validate_root
from .qualification import commit


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_spec(spec):
    admission = spec["admission"]
    require(spec["schema"] == "ab-b-conditional-feasibility-native-v1"
            and spec["execution_enabled"] is True and spec["automatic_replay"] is False,
            "Expected the separately admitted conditional feasibility contract")
    require(admission["conditional_vetoes_passed"] is True and admission["timing_admitted"] is True
            and admission["original_hidden_states_unknown"] == 50 and admission["prospective_outcomes_at_freeze"] == 0
            and admission["preserved_act_unknown"] == ["2036103200/home/24_7101", "2036103204/home/24_7101"],
            "Pre-outcome evidence binding differs")
    require(spec["limits"] == spec["shards"][0]["limits"] == LIMITS and spec["active_shard"] == 1,
            "The native scientific dose differs from the registered per-root caps")
    require(len(spec["shards"]) == 1 and spec["maximum_roots"] == 1, "One fixed root is required for this session")
    validate_root(spec["root"])


def bind_head(reference, endpoint, spec, archive, data):
    checkpoint = endpoint["checkpoint"]
    incoming = archive_member(archive, checkpoint["path"], {k: checkpoint[k] for k in ("bytes", "sha256")})
    loaded = torch.load(io.BytesIO(incoming), map_location="cpu", weights_only=False)
    binding = loaded["binding"]
    seed = endpoint["seed"]
    require(loaded["schema"] == "ab-b-matched-recovery-head-v1" and loaded["completed_updates"] == 500
            and (binding["contract_id"], binding["tag"], binding["seed"], binding["arm"]) ==
            (spec["fit_contract"], f"RECOVERY_{seed}", seed, "RECOVERY")
            and binding["input_cache"] == spec["cache"]["member"], "The exact fitted recovery payload differs")
    model = loaded["model"]
    require(np.array_equal(model["minimum"].numpy(), data["minimum"])
            and np.array_equal(model["span"].numpy(), data["span"])
            and np.array_equal(reference.minimum, data["minimum"])
            and np.array_equal(reference.span, data["span"]), "Action normalization differs")
    reference.head.net.load_state_dict(
        {name.removeprefix("base."): tensor for name, tensor in model.items() if name.startswith("base.")}, strict=True)
    return dict(seed=seed, checkpoint=checkpoint, inference_calls=0)


def run(spec, output, env_source, scene, teacher, heads_path, deadline):
    check_spec(spec)
    started = time.monotonic()
    import mujoco

    sys.path.insert(0, str(env_source))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    require(torch.cuda.is_available() and torch.cuda.get_device_name(0) == "Tesla T4", "Qualified T4 required")
    library = Path(mujoco.__file__).parent/"libmujoco.so.3.3.7"
    require(mujoco.__version__ == "3.3.7" and file_proof(library)["sha256"] == spec["mujoco_library_sha256"],
            "Original native library differs")
    expected_threads = spec["admission"]["render_threads"]
    require(os.environ.get("LP_NUM_THREADS") == (None if expected_threads is None else str(expected_threads)),
            "Renderer thread binding differs")
    available_cpus = len(os.sched_getaffinity(0))
    require(available_cpus >= spec["admission"]["minimum_cpus"], "Colab CPU allocation is below the native timing profile")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    root = Path("/kaggle/input")
    data, *_ = load_cache(mounted_archive(root, spec["cache"]["archive"]), spec)
    archive = mounted_archive(root, spec["fit_archive"])
    models = {}
    loaded = []
    endpoints = [spec["endpoints"][index] for index in spec["shards"][0]["endpoint_indexes"]]
    require(tuple(row["seed"] for row in endpoints) == SEEDS and all(row["arm"] == "RECOVERY" for row in endpoints),
            "Both exact registered recovery heads are required")
    for endpoint in endpoints:
        require(time.monotonic() < deadline, "The native deadline expired during model loading")
        reference = FTE6(teacher, heads_path, spec["teacher_files"], spec["head_files"], 6101, "cuda:0",
                         teacher_encoder_tensor_sha=spec["encoder_tensor_sha256"])
        evidence = bind_head(reference, endpoint, spec, archive, data)
        models[endpoint["seed"]] = reference
        loaded.append(evidence)
    env = PushT(scene, max_steps=1000)
    try:
        require(env.model.opt.timestep == .002 and env.max_steps == 1000, "Original native clock or horizon differs")
        env.renderer._gl_context.make_current()
        from OpenGL import GL
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        require(spec["render_vendor"] in GL.glGetString(GL.GL_VENDOR).decode(), "Renderer vendor differs")
        commit(output/"PILOT_LOAD_EVIDENCE.json", dict(checkpoints=loaded, renderer=renderer,
               render_threads=expected_threads, available_cpus=available_cpus,
               elapsed_seconds=time.monotonic()-started, setup_inference_calls=0))
        ledger = NativeLedger(output, 1, spec, deadline)
        run_one_root(env, mujoco, check_xy_pose_match, ledger, spec["root"], models)
    finally:
        env.close()


if __name__ == "__main__":
    frozen, output, env_source, scene, teacher, heads, deadline = sys.argv[1:]
    spec = json.loads(Path(frozen).read_bytes())
    check_spec(spec)
    output = Path(output)
    output.mkdir()
    run(spec, output, Path(env_source), Path(scene), Path(teacher), Path(heads), float(deadline))
