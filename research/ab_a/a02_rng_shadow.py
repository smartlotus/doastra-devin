"""Five original G05 queries: test isolated active/shadow streams on a saved cut."""

import hashlib
import importlib
import json
from pathlib import Path
import random
import signal

from a02_cloud_native import adjacent_inference_batch, digest, exact_file, write_json
from a02_fte_parity import check, read, read_trace


ORDER = ("baseline_0", "baseline_1", "with_shadow_0", "shadow", "with_shadow_1")
SEEDS = {"active_noise": 9281, "active_diffusion": 9282, "shadow_noise": 9381, "shadow_diffusion": 9382}


def run(spec, teacher, archive, output):
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    if (not output.resolve().is_relative_to(Path("/kaggle/working")) or spec["seeds"] != SEEDS
            or spec["query_order"] != list(ORDER) or spec["query_cap"] != 5):
        raise ValueError("The RNG/shadow scope differs")
    output.mkdir()
    write_json(output / "ATTEMPT.json", {"run_id": spec["run_id"], "automatic_replay": False})
    old = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("RNG budget expired")))
    signal.alarm(600)
    try:
        for name, sha in spec["runtime_sources"].items():
            if digest(Path(importlib.import_module(name).__file__)) != sha:
                raise ValueError("Original serving source differs")
        check(teacher / "AB_A_INPUT_MANIFEST.json", spec["teacher_manifest"])
        for item in read(teacher / "AB_A_INPUT_MANIFEST.json")["files"]:
            if Path(item["path"]).name != item["path"]:
                raise ValueError("Unexpected teacher member")
            check(teacher / item["path"], item)
        observations = read_trace(archive, spec["accepted_compute"], spec["trace_manifest"], spec["expected_compute"])
        if torch.cuda.get_device_name(0) != "Tesla T4":
            raise ValueError("The frozen T4 accelerator is required")
        device = torch.device("cuda:0")
        config = PreTrainedConfig.from_pretrained(str(teacher), local_files_only=True)
        config.device = "cuda"

        def ambient():
            state = np.random.get_state()
            return (random.getstate(), state[0], state[1].tobytes(), state[2:],
                    torch.get_rng_state().numpy().tobytes(), torch.cuda.get_rng_state(0).cpu().numpy().tobytes())

        baseline_ambient = ambient()
        with torch.random.fork_rng(devices=[0]):
            policy = DiffusionPolicy.from_pretrained(str(teacher), config=config, local_files_only=True).eval()
            pre, post = make_pre_post_processors(config, pretrained_path=str(teacher),
                preprocessor_overrides={"device_processor": {"device": "cuda"}})
        if ambient() != baseline_ambient:
            raise ValueError("Model construction leaked ambient RNG")
        batch = adjacent_inference_batch(pre, config, read(teacher / "info.json")["features"], device, observations)
        evidence, rows = {}, []
        with torch.inference_mode():
            conditioning = policy.diffusion._prepare_global_conditioning(batch)
            if conditioning.shape != (1, 266) or not torch.isfinite(conditioning).all():
                raise ValueError("Unexpected teacher conditioning")
            evidence["conditioning"] = conditioning.cpu().numpy()
            streams = {name: torch.Generator(device=device).manual_seed(seed) for name, seed in SEEDS.items()}
            initial = {name: generator.get_state().clone() for name, generator in streams.items()}
            for index, label in enumerate(ORDER):
                if (output / "STOP").exists():
                    raise RuntimeError("STOP applies to RNG/shadow qualification")
                if index == 2:
                    for name in ("active_noise", "active_diffusion"):
                        streams[name].set_state(initial[name])
                active_before = {name: streams[name].get_state().clone() for name in ("active_noise", "active_diffusion")}
                prefix = "shadow" if label == "shadow" else "active"
                write_json(output / "RNG_PROGRESS.json", {"run_id": spec["run_id"], "entered_queries": index + 1,
                    "completed_queries": index, "query": label, "automatic_replay": False})
                noise = torch.randn((1, int(config.horizon), 2), device=device,
                                    generator=streams[prefix + "_noise"])
                raw = policy.diffusion.conditional_sample(1, global_cond=conditioning, noise=noise,
                                                         generator=streams[prefix + "_diffusion"])
                physical = post(raw)
                arrays = [value.detach().cpu().numpy() for value in (raw, physical)]
                if any(value.shape != (1, 16, 2) or not np.isfinite(value).all() for value in arrays):
                    raise ValueError("Malformed original teacher proposal")
                evidence[label + "_raw"], evidence[label + "_physical"] = arrays
                evidence[label + "_noise"] = noise.cpu().numpy()
                if ambient() != baseline_ambient:
                    raise ValueError("A query leaked ambient RNG state")
                if label == "shadow" and any(not torch.equal(state, streams[name].get_state())
                                              for name, state in active_before.items()):
                    raise ValueError("Shadow query advanced active RNG")
                for name, generator in streams.items():
                    evidence[label + "_rng_" + name] = generator.get_state().cpu().numpy()
                rows.append({"query": label, "raw_sha256": hashlib.sha256(arrays[0].tobytes()).hexdigest(),
                             "physical_sha256": hashlib.sha256(arrays[1].tobytes()).hexdigest()})
            for index in (0, 1):
                for suffix in ("raw", "physical", "noise", "rng_active_noise", "rng_active_diffusion"):
                    if not np.array_equal(evidence[f"baseline_{index}_{suffix}"], evidence[f"with_shadow_{index}_{suffix}"]):
                        raise ValueError("Shadow query changed the active sequence")
        np.savez_compressed(output / "rng_shadow_trace.npz", **evidence)
        result = {"run_id": spec["run_id"], "status": "A02_RNG_SHADOW_PASS_ENGINEERING_ONLY",
                  "query_order": list(ORDER), "seeds": SEEDS, "rows": rows, "active_queries": 4,
                  "shadow_queries": 1, "model_queries": 5, "conditioning_forwards": 1,
                  "model_constructions": 1, "native_controls": 0, "resets": 0, "optimizer_steps": 0,
                  "ambient_rng_unchanged": True, "active_sequence_exact": True, "device": "Tesla T4",
                  "compute": spec["accepted_compute"]["compute"], "input_archive": spec["accepted_compute"]["archive"],
                  "runtime_sources": spec["runtime_sources"], "automatic_replay": False, "a03_open": False}
        write_json(output / "RNG_PROGRESS.json", {"run_id": spec["run_id"], "entered_queries": 5,
                   "completed_queries": 5, "automatic_replay": False})
        write_json(output / "AB_A_RNG_SHADOW.json", result)
        return result
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def cloud_job(spec, source_root):
    import os
    import subprocess
    import tempfile
    from act_drive_transport import make_archive
    from environment import prepare

    inputs, work = Path("/kaggle/input"), Path("/kaggle/working")
    teacher = exact_file(inputs, "AB_A_INPUT_MANIFEST.json", spec["teacher_manifest"]["sha256"]).parent
    environment = exact_file(inputs, "manifest.json", spec["environment_sha256"]).parent
    archive_pin = spec["accepted_compute"]["archive"]
    archive = exact_file(inputs, archive_pin["name"], archive_pin["sha256"])
    output = work / spec["run_id"]
    if output.exists() or (work / "STOP").exists():
        raise FileExistsError("Reconcile the original RNG/shadow attempt")
    with tempfile.TemporaryDirectory(prefix="ab-a-rng-runtime-") as folder:
        scratch = Path(folder)
        config = scratch / "SPEC.json"
        write_json(config, spec)
        python = prepare(environment, scratch / "environment", spec["environment_sha256"], {
            "versions": spec["versions"], "lerobot_source_hashes": {
                name.removeprefix("lerobot.").replace(".", "/") + ".py": sha
                for name, sha in spec["runtime_sources"].items()}})
        code = ("import sys,json;from pathlib import Path;sys.path.insert(0,sys.argv[1]);"
                "from a02_rng_shadow import run;spec,teacher,archive,output=map(Path,sys.argv[2:]);"
                "run(json.loads(spec.read_bytes()),teacher,archive,output)")
        env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
        subprocess.run([str(python), "-I", "-B", "-c", code, *map(str, (source_root, config, teacher, archive, output))],
                       check=True, timeout=630, env=env)
    target = work / (spec["run_id"] + ".tar.gz")
    manifest = make_archive(output, target)
    sha = digest(target)
    final = work / f"doastra_{spec['run_id']}_{sha[:16]}.tar.gz"
    target.rename(final)
    write_json(work / "AB_A_RNG_ARCHIVE_RECEIPT.json", {
        "status": "RNG_SHADOW_COMPUTED_AWAITING_DRIVE", "run_id": spec["run_id"],
        "archive": {"name": final.name, "bytes": final.stat().st_size, "sha256": sha, "files": manifest},
        "automatic_replay": False})
    write_json(work / "AB_A_RNG_SHADOW.json", read(output / "AB_A_RNG_SHADOW.json"))
