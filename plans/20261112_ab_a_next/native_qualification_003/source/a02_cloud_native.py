"""A02 single-control engineering probe, executed only in the Kaggle draft."""

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import urlsplit


CAMERAS = ("cam_top", "cam_side")
JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
DRIVE = "https://www.googleapis.com/drive/v3/files"


def write_json(path, value):
    pending = path.with_suffix(".part")
    with pending.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    pending.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_transition(np, folder, run_id, before, after, state):
    """Commit the two native observations before entering the teacher query."""
    target = folder / "AB_A_NATIVE_TRANSITION.npz"
    receipt = folder / "AB_A_NATIVE_TRANSITION.json"
    if target.exists() or receipt.exists():
        raise FileExistsError("Reconcile the existing native transition")
    pending = target.with_suffix(".npz.part")
    with pending.open("xb") as stream:
        np.savez_compressed(stream, **{key: np.stack([before[key], after[key]]) for key in (*CAMERAS, *JOINTS)})
    pending.replace(target)
    write_json(receipt, {"run_id": run_id, "control_window": [0, 1], "state": state,
                         "artifact": {"name": target.name, "bytes": target.stat().st_size, "sha256": digest(target)},
                         "model_queries": 0, "automatic_replay": False})


def exact_file(root, name, expected):
    files = [path for path in root.rglob(name) if path.is_file() and digest(path) == expected]
    if len(files) != 1:
        raise ValueError(f"Expected one hash-bound {name}; found {len(files)}")
    return files[0]


def metadata(drive, file_id, fields):
    with drive.request("GET", f"{DRIVE}/{file_id}", params={"fields": fields}) as response:
        return response.json()


def restore_input(drive, spec, scratch):
    bound = spec["native"]
    meta = metadata(drive, bound["file_id"], "id,parents,size,sha256Checksum,trashed")
    if (meta["id"], meta["parents"], int(meta["size"]), meta["sha256Checksum"], meta["trashed"]) != (
        bound["file_id"], [spec["folder_id"]], bound["bytes"], bound["sha256"], False
    ):
        raise ValueError("Drive input metadata differs from the frozen archive")
    archive = scratch / "native.tar"
    total = 0
    with drive.request("GET", f"{DRIVE}/{bound['file_id']}", params={"alt": "media"},
                       stream=True) as response, archive.open("xb") as stream:
        for chunk in response.iter_content(1024 * 1024):
            total += len(chunk)
            if total > bound["bytes"]:
                raise ValueError("Drive input exceeded the frozen size")
            stream.write(chunk)
    if total != bound["bytes"] or digest(archive) != bound["sha256"]:
        raise ValueError("Drive input full-byte verification failed")
    root = scratch / "restored"
    with tarfile.open(archive, "r:") as stream:
        names = set()
        for member in stream.getmembers():
            path = Path(member.name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts
                    or not path.parts or (path.parts[0] != "native" and path.as_posix() != "MANIFEST.json")
                    or member.name in names):
                raise ValueError("Unexpected member in frozen native archive")
            names.add(member.name)
        stream.extractall(root, filter="data")
    return root


def archive_result(drive, spec, evidence, working, file_id):
    from act_drive_transport import make_archive

    archive = working / f"{spec['run_id']}.tar.gz"
    manifest = make_archive(evidence, archive)
    sha = digest(archive)
    proof = {"name": f"doastra_{spec['run_id']}_{sha[:16]}.tar.gz",
             "bytes": archive.stat().st_size, "sha256": sha, "files": manifest}
    # Allocate and record the Drive object ID before sending the archive. Even a
    # lost commit response can then be reconciled against this exact object.
    receipt = {"schema": "cloud-direct-write-v1", "run_id": spec["run_id"],
               "folder_id": spec["folder_id"], "archive": proof,
               "intended_file_id": file_id, "automatic_replay": False}
    write_json(working / "AB_A_ARCHIVE_INTENT.json", receipt)
    with drive.request(
        "POST", "https://www.googleapis.com/upload/drive/v3/files",
        params={"uploadType": "resumable", "fields": "id,name,size,parents,sha256Checksum"},
        headers={"X-Upload-Content-Length": str(proof["bytes"]),
                 "X-Upload-Content-Type": "application/gzip"},
        json={"id": file_id, "name": proof["name"], "parents": [spec["folder_id"]],
              "appProperties": {"doastra_line": "ab_a", "run_id": spec["run_id"], "sha256": proof["sha256"]}},
    ) as response:
        location = response.headers["Location"]
    parsed = urlsplit(location)
    if (parsed.scheme, parsed.netloc) != ("https", "www.googleapis.com"):
        raise ValueError("Unexpected upload endpoint")
    drive.resume_upload(location, archive, proof["bytes"])
    meta = metadata(drive, file_id, "id,name,parents,size,sha256Checksum,trashed")
    if (meta["id"], meta["name"], meta["parents"], int(meta["size"]), meta["sha256Checksum"], meta["trashed"]) != (
        file_id, proof["name"], [spec["folder_id"]], proof["bytes"], proof["sha256"], False
    ):
        raise ValueError("Output archive metadata differs")
    if drive.readback_sha(file_id) != (proof["bytes"], proof["sha256"]):
        raise ValueError("Output archive full-byte verification failed")
    result = evidence / "AB_A_NATIVE_RESULT.json"
    receipt.update(status="FULL_BYTE_SHA256_PASS",
                   uploaded={"file_id": file_id, "provider_readback": "FULL_BYTE_SHA256_PASS",
                             **{key: proof[key] for key in ("name", "bytes", "sha256")}},
                   compact_results=[{"name": result.name, "bytes": result.stat().st_size, "sha256": digest(result)}])
    write_json(working / "AB_A_DRIVE_RECEIPT.json", receipt)
    shutil.copyfile(result, working / result.name)
    archive.unlink()
    shutil.rmtree(evidence)


def adjacent_inference_batch(pre, config, features, device, observations):
    import torch
    from lerobot.policies.utils import build_inference_frame
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    frames = []
    for observation in observations:
        processed = pre(build_inference_frame(observation=observation, ds_features=features, device=device))
        frames.append({OBS_STATE: processed[OBS_STATE], OBS_IMAGES: torch.stack(
            [processed[key] for key in config.image_features], dim=-4)})
    if len(frames) != 2:
        raise ValueError("Expected two adjacent inference observations")
    return {key: torch.stack([frame[key] for frame in frames], dim=1) for key in (OBS_STATE, OBS_IMAGES)}


def preflight_adjacent_inputs(teacher_manifest):
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    teacher = teacher_manifest.parent
    config = PreTrainedConfig.from_pretrained(str(teacher), local_files_only=True)
    config.device = "cpu"
    pre, _ = make_pre_post_processors(config, pretrained_path=str(teacher),
                                      preprocessor_overrides={"device_processor": {"device": "cpu"}})
    features = json.loads((teacher / "info.json").read_text(encoding="utf8"))["features"]
    observations = [{**{key: np.full((224, 224, 3), level, dtype=np.uint8) for key in CAMERAS},
                     **dict.fromkeys(JOINTS, 0.0)} for level in (16, 176)]
    with torch.inference_mode():
        batch = adjacent_inference_batch(pre, config, features, torch.device("cpu"), observations)
    if (batch[OBS_STATE].shape != (1, 2, 5) or batch[OBS_IMAGES].shape != (1, 2, 2, 3, 224, 224)
            or not all(torch.isfinite(value).all() for value in batch.values())
            or not torch.all(batch[OBS_IMAGES][:, 0] < batch[OBS_IMAGES][:, 1])):
        raise ValueError("The adjacent inference batch differs from the observation-only contract")
    return {"status": "A02_ADJACENT_INFERENCE_BATCH_PASS", "tensor_shapes": {
        key: list(value.shape) for key, value in batch.items()}, "model_constructions": 0,
        "model_queries": 0, "native_controls": 0, "automatic_replay": False}


def run_probe(spec, restored, evidence, teacher_manifest, model):
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    paths = spec["native_paths"]
    scene, env_source = (exact_file(restored, paths[key]["name"], paths[key]["sha256"])
                         for key in ("scene", "env"))
    info_root = teacher_manifest.parent if spec.get("info_from_teacher") else restored
    info = exact_file(info_root, paths["info"]["name"], paths["info"]["sha256"])
    sys.path.insert(0, str(env_source.parent))
    from env_gym_ee import PushT
    import mujoco

    progress_path = spec.get("progress_path")
    progress = dict(run_id=spec["run_id"], model_constructions=0, model_queries=0,
                    native_controls=0, resets=0, phase="imports_complete", automatic_replay=False)
    def mark(phase, **counts):
        progress.update(phase=phase, **counts)
        if progress_path:
            write_json(Path(progress_path), progress)

    if teacher_manifest.parent != model.parent or not torch.cuda.is_available():
        raise ValueError("Verified teacher mount or CUDA unavailable")
    if "T4" not in torch.cuda.get_device_name(0):
        raise ValueError("The frozen accelerator is Tesla T4")
    torch.set_num_threads(1)
    device = torch.device("cuda")
    config = PreTrainedConfig.from_pretrained(str(model.parent), local_files_only=True)
    config.device = "cuda"
    if config.n_obs_steps != 2:
        raise ValueError("Teacher does not accept an adjacent two-frame window")
    mark("model_construction_entered", model_constructions=1)
    policy = DiffusionPolicy.from_pretrained(str(model.parent), config=config, local_files_only=True).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=str(model.parent),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    features = json.loads(info.read_text(encoding="utf8"))["features"]

    def capture(observation):
        return {**{key: float(observation[key]) for key in JOINTS},
                **{key: np.asarray(observation[key]).copy() for key in CAMERAS}}

    with closing(PushT(scene)) as env:
        mark("reset_entered", resets=1)
        reset, _ = env.reset(seed=spec["reset_seed"])
        before = capture(reset)
        mark("reset_observation_captured")
        mark("native_control_entered", native_controls=1)
        try:
            current, _, terminated, truncated, info_out = env.step(np.asarray(spec["action"], dtype=np.float32))
        except Exception:
            mark("native_control_raised", observed_control=int(env.current_step))
            raise
        mark("native_control_returned", observed_control=int(env.current_step),
             terminated=bool(terminated), truncated=bool(truncated))
        after = capture(current)
        if env.current_step != 1 or terminated or truncated:
            raise ValueError("Expected one live native transition")
        state = {key: float(info_out[key]) for key in ("dxy", "dyaw")}
        if progress_path:
            save_transition(np, Path(progress_path).parent, spec["run_id"], before, after, state)
        mark("native_transition_captured")

    with torch.inference_mode():
        policy.reset()
        mark("teacher_preprocessing_entered")
        batch = adjacent_inference_batch(pre, config, features, device, (before, after))
        noise = torch.randn((1, int(config.horizon), 2), device=device,
                            generator=torch.Generator(device=device).manual_seed(spec["noise_seed"]))
        mark("teacher_query_entered", model_queries=1)
        raw = policy.diffusion.conditional_sample(
            1, global_cond=policy.diffusion._prepare_global_conditioning(batch), noise=noise,
            generator=torch.Generator(device=device).manual_seed(spec["diffusion_seed"]))
        physical = post(raw)
    raw, physical = raw.detach().cpu().numpy(), physical.detach().cpu().numpy()
    if any(a.shape != (1, 16, 2) or not np.isfinite(a).all() for a in (raw, physical)):
        raise ValueError("Malformed teacher result")
    observations = {key: np.stack([before[key], after[key]]) for key in (*CAMERAS, *JOINTS)}
    np.savez_compressed(evidence / "native_trace.npz", raw=raw, physical=physical, **observations)
    write_json(evidence / "AB_A_NATIVE_RESULT.json", {
        "status": "A02_NON_RESET_TEACHER_QUERY_PASS_ENGINEERING_ONLY",
        "run_id": spec["run_id"], "control_window": [0, 1], "reset_seed": spec["reset_seed"],
        "action": spec["action"], "resets": 1, "native_controls": 1, "model_queries": 1,
        "model_constructions": 1, "optimizer_steps": 0, "device": torch.cuda.get_device_name(0),
        "teacher_sha256": spec["teacher_sha256"], "scene_sha256": paths["scene"]["sha256"],
        "native_archive_sha256": spec["native"]["sha256"], "raw_shape": list(raw.shape),
        "physical_shape": list(physical.shape), "mujoco": mujoco.__version__, **state,
    })
    mark("probe_committed")


def main(spec):
    from act_drive_transport import DriveSession, load_secret

    working = Path("/kaggle/working")
    evidence = working / spec["run_id"]
    if any((working / name).exists() for name in (
        spec["run_id"], "AB_A_DRIVE_RECEIPT.json", "AB_A_NATIVE_FAILURE.json", "AB_A_ARCHIVE_INTENT.json"
    )):
        raise FileExistsError("Reconcile this attempt without running the probe again")
    def deadline(*_):
        raise TimeoutError("A02 cloud probe reached the frozen time limit")
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(spec["work_seconds"])
    stage = "drive_admission"
    try:
        drive = DriveSession(load_secret())
        folder = metadata(drive, spec["folder_id"], "id,mimeType,trashed,capabilities(canAddChildren)")
        if (folder["id"], folder["mimeType"], folder["trashed"], folder["capabilities"]["canAddChildren"]) != (
            spec["folder_id"], "application/vnd.google-apps.folder", False, True
        ):
            raise ValueError("A02 Drive destination is not writable")
        if shutil.disk_usage(working).free < 512 * 1024**2:
            raise ValueError("Insufficient cloud evidence staging space")
        with drive.request("GET", DRIVE, params={"fields": "files(id),nextPageToken", "q":
                f"'{spec['folder_id']}' in parents and trashed = false and "
                f"appProperties has {{ key='run_id' and value='{spec['run_id']}' }}"}) as response:
            prior = response.json()
        if prior.get("files") or prior.get("nextPageToken"):
            raise FileExistsError("A Drive object already exists for this A02 run ID")
        with drive.request("GET", f"{DRIVE}/generateIds", params={"count": 1, "space": "drive"}) as response:
            file_id, = response.json()["ids"]
        stage = "inputs_and_environment"
        with tempfile.TemporaryDirectory(prefix=spec["run_id"]) as temp:
            scratch = Path(temp)
            restored = restore_input(drive, spec, scratch)
            inputs = Path("/kaggle/input")
            teacher_manifest = exact_file(inputs, "AB_A_INPUT_MANIFEST.json", spec["teacher_manifest_sha256"])
            model = teacher_manifest.with_name("model.safetensors")
            manifest = json.loads(teacher_manifest.read_text(encoding="utf-8-sig"))
            model_bound = False
            for member in manifest["files"]:
                name = member["path"]
                if (Path(name).name != name or "\\" in name
                        or digest(teacher_manifest.with_name(name)) != member["sha256"]):
                    raise ValueError("Teacher bundle differs from the frozen manifest")
                if name == model.name:
                    model_bound = member["sha256"] == spec["teacher_sha256"]
            if manifest["teacher_model_sha256"] != spec["teacher_sha256"] or not model_bound:
                raise ValueError("Teacher weight identity mismatch")
            env_root = exact_file(inputs, "manifest.json", spec["environment_manifest_sha256"]).parent
            venv = scratch / "venv"
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", venv], check=True, timeout=120)
            python = venv / "bin/python"
            env = dict(os.environ, PIP_NO_INDEX="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                       MUJOCO_GL="egl", CUBLAS_WORKSPACE_CONFIG=":4096:8")
            # Pass only non-secret settings to the model worker.
            for key in ("DOASTRA_GDRIVE_OAUTH_JSON", "KAGGLE_USER_SECRETS_TOKEN"):
                env.pop(key, None)
            subprocess.run([sys.executable, "-m", "pip", "--python", python, "install", "--quiet",
                            "--no-index", "--require-hashes", "--find-links", env_root / "wheels",
                            "-r", env_root / "linux_requirements.lock"], check=True, timeout=1200, env=env)
            stage = "native_probe"
            evidence.mkdir()
            args = (spec, str(restored), str(evidence), str(teacher_manifest), str(model))
            code = ("import json,sys; from pathlib import Path; "
                    "from a02_cloud_native import run_probe; "
                    "spec,*paths=json.loads(sys.argv[1]); run_probe(spec,*map(Path,paths))")
            subprocess.run([python, "-B", "-c", code, json.dumps(args)], check=True, timeout=480, env=env,
                           cwd=Path(__file__).parent)
            stage = "cloud_archive"
            archive_result(drive, spec, evidence, working, file_id)
    except Exception as error:
        write_json(working / "AB_A_NATIVE_FAILURE.json", {"status": "A02_NOT_ACCEPTED", "stage": stage,
                   "error_type": type(error).__name__, "run_id": spec["run_id"], "automatic_replay": False})
        raise RuntimeError(f"A02 failed at {stage}: {type(error).__name__}") from None
    finally:
        signal.alarm(0)
