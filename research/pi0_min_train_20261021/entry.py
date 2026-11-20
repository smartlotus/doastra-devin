"""Production same-VM two-process loop; allocation remains with the resource owner."""
import argparse
from pathlib import Path
import subprocess
import sys
from .core import CAMERAS, TASK, Input, Processor, load_tokenizer, make_config, read, sha, write


def native_processor_check(root,source,tokenizer):
    import torch
    from lerobot.policies.pi0.processor_pi0 import Pi0NewLineProcessor  # registry
    from lerobot.processor import PolicyProcessorPipeline
    native=PolicyProcessorPipeline.from_pretrained(root/"native_processor",config_filename="policy_preprocessor.json",
        local_files_only=True,overrides={"tokenizer_processor":{"tokenizer":tokenizer},"device_processor":{"device":"cpu"}})
    expected=read(root/"TOKENIZER_PROCESSOR_RESULT.json")
    processor=Processor(source.manifest["stats"],tokenizer)
    for cursor in range(3):
        raw=source.raw(cursor);custom=processor(raw)
        batch={"task":[TASK.rstrip("\n")],"observation.state":torch.from_numpy(raw["observation.state"].copy()).float(),
            "action":torch.from_numpy(raw["action"].copy()).float(),"action_is_pad":torch.from_numpy(raw["action_is_pad"].copy())}
        batch.update({k:torch.from_numpy(raw[k].copy()).permute(0,3,1,2).float()/255 for k in CAMERAS})
        restored=native(batch)
        for key in custom:
            if not torch.equal(custom[key],restored[key]):raise ValueError("Cold native processor differs: "+key)
        if custom["observation.language.tokens"].tolist()!=expected["rows"][cursor]["tokens"]:
            raise ValueError("Pinned tokenizer differs from measured prompt tokens")
    return "ACTUAL_COLD_NATIVE_PROCESSOR_EQUAL_THREE_REAL_ANCHORS"


def preflight(root):
    root = Path(root).resolve()
    contract = read(root / "CONTRACT.json")
    cfg = make_config(root / "base/config.json")
    source = Input(root / "input")
    if sha(root / "input/INPUT.json") != contract["input_sha256"]:
        raise ValueError("Input contract differs")
    for name, digest in contract["source_files"].items():
        if sha(root / name) != digest:
            raise ValueError("Source closure differs: " + name)
    missing = [n for n in ("TOKENIZER_FILES.json", "PUBLIC_STORAGE.json", "NAMESPACE.json", "drive_transport.py", "base/model.safetensors")
               if not (root / n).is_file()]
    token_status = "NOT_RUN_ASSET_NOT_BOUND"
    processor_status="NOT_RUN_ASSET_NOT_BOUND"
    if (root / "TOKENIZER_FILES.json").is_file():
        tokenizer = load_tokenizer(root / "tokenizer", read(root / "TOKENIZER_FILES.json"))
        from .core import TASK
        actual = tokenizer([TASK], max_length=48, padding="max_length", truncation=True, return_tensors="pt")
        if actual["input_ids"].shape != (1,48):
            raise ValueError("Actual tokenizer output shape mismatch")
        token_status = "ACTUAL_LOCAL_ASSET_PASS"
        processor_status=native_processor_check(root,source,tokenizer)
    try:
        from transformers.models.siglip import check
        native_patch = bool(check.check_whether_transformers_replace_is_installed_correctly())
    except ImportError:
        native_patch = False
    return dict(status="MODEL_BOUNDARY_READY" if not missing and native_patch else "EXTERNAL_ASSET_BOUNDARY_NOT_READY",
        missing=missing, tokenizer=token_status, processor=processor_status, official_transformers_patch_available=native_patch,
        actual_input_root=source.manifest["source_root"], valid_counts=source.manifest["valid_counts"],
        camera_order=list(cfg.image_features), n_obs_steps=cfg.n_obs_steps,
        chunk_size=cfg.chunk_size, n_action_steps=cfg.n_action_steps,
        model_constructions=0, pretrained_pi0_loads=0, optimizer_updates=0)


def compare(main, replay, rtol, atol, path="state"):
    import numpy as np
    import torch
    if isinstance(main, torch.Tensor):
        if not isinstance(replay, torch.Tensor) or main.shape != replay.shape or main.dtype != replay.dtype:
            raise ValueError("Tensor identity differs: " + path)
        same = torch.allclose(main.float(), replay.float(), rtol=rtol, atol=atol) if main.is_floating_point() else torch.equal(main, replay)
        if not same: raise ValueError("Tensor replay differs: " + path)
    elif isinstance(main, np.ndarray):
        if not np.array_equal(main, replay): raise ValueError("RNG array differs: " + path)
    elif isinstance(main, dict):
        if not isinstance(replay, dict) or set(main) != set(replay): raise ValueError("State keys differ: " + path)
        for k in main: compare(main[k], replay[k], rtol, atol, path+"/"+str(k))
    elif isinstance(main, (list,tuple)):
        if type(main) is not type(replay) or len(main) != len(replay): raise ValueError("Sequence differs: " + path)
        for n,(a,b) in enumerate(zip(main,replay)): compare(a,b,rtol,atol,path+"/"+str(n))
    elif isinstance(main, float):
        if not np.isfinite(main) or not np.isfinite(replay) or abs(main-replay) > atol + rtol*abs(main):
            raise ValueError("Float replay differs: " + path)
    elif main != replay: raise ValueError("Exact state differs: " + path)


def run(root):
    import os
    import torch
    root = Path(root).resolve()
    result = preflight(root)
    if result["status"] != "MODEL_BOUNDARY_READY":
        raise RuntimeError(result)
    # Root launcher/controller provides one guard; each child finishes before next.
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    for phase in ("main", "replay"):
        with (root / (phase + ".log")).open("xb") as stream:
            completed = subprocess.run([sys.executable, "-B", "-m", "research.pi0_min_train_20261021.worker",
                "--root", str(root), "--phase", phase], cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
        write(root / (phase + "_EXIT.json"), dict(exit_code=completed.returncode, process_exited=True))
        if completed.returncode != 0: raise RuntimeError("Preserved child failure: " + phase)
        phase_result = read(root / ("RESULT_" + phase + ".json"))
        if phase_result["status"].startswith("PAUSED"): return phase_result
    reference = torch.load(root / "checkpoints/step3.pt", map_location="cpu", weights_only=False)
    replay = torch.load(root / "checkpoints/replay_step3.pt", map_location="cpu", weights_only=False)
    contract = read(root / "CONTRACT.json")
    for key in ("schema", "identity", "parameters", "frozen_hashes", "optimizer", "scheduler", "rng", "sampler",
                "optimizer_updates", "micro_forwards", "precision", "scaler", "accumulation", "gradients_at_boundary", "parameter_order"):
        compare(reference[key], replay[key], contract["replay_rtol"], contract["replay_atol"], key)
    for key in ("anchor", "update", "input_hash", "loss", "valid_action_vectors", "true_action_dim"):
        compare(reference["metrics"][-1][key], replay["metrics"][-1][key], contract["replay_rtol"], contract["replay_atol"], "next/"+key)
    result = dict(status="SAME_VM_3_PLUS_1_REPLAY_PASS_PENDING_FINAL_PERSISTENCE_AND_RELEASE",
        optimizer_updates=4, training_forwards=4, main_optimizer_updates=3, replay_optimizer_updates=1,
        model_loads=2, same_vm_new_process_restore=True, student_behavior="NOT_EVALUATED", formal_models=0)
    from .storage import Storage
    write(root / "LOOP_RESULT.json", result)
    Storage(root).commit(root / "LOOP_RESULT.json", "loop_result")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("inspect", "run"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = preflight(args.root) if args.command == "inspect" else run(args.root)
    if args.output: write(args.output, result)
    print(__import__("json").dumps(result))
