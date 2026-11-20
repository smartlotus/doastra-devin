"""One process per main/replay phase; checkpoint only complete optimizer steps."""
from __future__ import annotations
import argparse
import hashlib
import math
import os
from pathlib import Path
import random
import time

from .core import Input, Processor, load_tokenizer, make_config, policy_class, read, sha, strict_load, verify_environment, write


def event(root, phase, name, **values):
    import json
    with (Path(root)/(phase+"_CALLS.jsonl")).open("a",encoding="utf8") as out:
        out.write(json.dumps(dict(phase=phase,event=name,epoch=time.time(),**values),allow_nan=False)+"\n")
        out.flush()
        os.fsync(out.fileno())


def tensor_sha(t):
    import torch
    return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def rng():
    import torch
    import numpy as np
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(value):
    import torch
    import numpy as np
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    torch.cuda.set_rng_state_all(value["cuda"])


def frozen(model):
    # Include buffers (including nonpersistent RoPE) as well as frozen parameters.
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: tensor_sha(v) for k, v in list(model.named_parameters()) + list(model.named_buffers())
            if k not in trainable}


def restore(model, optimizer, scheduler, saved, identity, frozen_hashes):
    import torch
    names = [k for k, p in model.named_parameters() if p.requires_grad]
    if saved["identity"] != identity or saved["frozen_hashes"] != frozen_hashes or saved["parameter_order"] != names:
        raise ValueError("Full-state restore identity mismatch")
    if saved["sampler"] != {"anchors": [0, 56, 112], "cursor": 2}:
        raise ValueError("Expected exact step2 sampler")
    target = dict(model.named_parameters())
    if set(saved["parameters"]) != set(names):
        raise ValueError("Checkpoint trainable key mismatch")
    with torch.no_grad():
        for k, value in saved["parameters"].items():
            if value.shape != target[k].shape or value.dtype != target[k].dtype:
                raise ValueError("Checkpoint parameter shape/dtype mismatch")
            target[k].copy_(value.to(target[k].device))
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    restore_rng(saved["rng"])
    return 2, list(saved["metrics"])


def parameters(model):
    return {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}


def save(root, name, model, optimizer, scheduler, cursor, identity, frozen_hashes, metrics, commit):
    import torch
    final = root / "checkpoints" / (name + ".pt")
    final.parent.mkdir(exist_ok=True)
    if final.exists():
        raise FileExistsError(final)
    temp = final.with_suffix(".pending")
    payload = dict(schema="pi0.full.training.state.v1", identity=identity,
        parameters=parameters(model), frozen_hashes=frozen_hashes,
        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng(),
        sampler=dict(anchors=[0, 56, 112], cursor=cursor), optimizer_updates=cursor,
        micro_forwards=cursor, precision="native_bfloat16_with_selected_float32",
        scaler=None, accumulation=1, gradients_at_boundary="cleared", metrics=metrics,
        parameter_order=[k for k, p in model.named_parameters() if p.requires_grad],
        elapsed_seconds=time.monotonic()-STARTED)
    with temp.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    restored = torch.load(temp, map_location="cpu", weights_only=False)
    if restored["identity"] != identity or restored["sampler"]["cursor"] != cursor:
        raise ValueError("Checkpoint local readback failed")
    os.link(temp, final)
    temp.unlink()
    receipt = commit(final, "checkpoint/" + name)
    write(root / "receipts" / (name + ".json"), dict(bytes=final.stat().st_size,
        sha256=sha(final), provider=receipt, safe_optimizer_boundary=True))
    return final


STARTED = time.monotonic()


def run(root, phase):
    import numpy as np
    import torch
    root = Path(root).resolve()
    contract = read(root / "CONTRACT.json")
    if contract["user_wall_cap"] != "NO_USER_CAP" or contract["user_cu_cap"] != "NO_USER_CAP":
        raise ValueError("Only the frozen new uncapped policy is supported")
    verify_environment(root)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set deterministic CUBLAS configuration before Python")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This recipe requires actual BF16 CUDA support")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(721021)
    np.random.seed(721021)
    torch.manual_seed(721021)
    torch.cuda.manual_seed_all(721021)
    from transformers.models.siglip import check
    if not check.check_whether_transformers_replace_is_installed_correctly():
        raise RuntimeError("Unmatched official pi0 transformers implementation")
    from .storage import Storage
    storage = Storage(root)
    # A new VM must pass its actual provider write/readback before model work.
    probe = root / ("probe_" + phase + ".json")
    write(probe, dict(task=contract["task_id"], phase=phase, epoch=time.time()))
    storage.commit(probe, "storage_probe")
    asset_lock = read(root / "ASSET_REVISIONS.json")
    token_lock = read(root / "TOKENIZER_FILES.json")
    source = Input(root / "input")
    proc = Processor(source.manifest["stats"], load_tokenizer(root / "tokenizer", token_lock))
    cfg = make_config(root / "base/config.json", "cpu")
    # Construction/loading occurs on the VM only. Never use PI0.from_pretrained.
    event(root,phase,"model_construction_entered")
    model = policy_class()(cfg)
    event(root,phase,"model_construction_returned")
    event(root,phase,"strict_pretrained_loading_entered")
    loading = strict_load(model, root / "base/model.safetensors", asset_lock["weight_sha256"])
    event(root,phase,"strict_pretrained_loading_returned",tensor_keys=len(loading["census"]))
    write(root / ("LOADING_" + phase + ".json"), loading)
    storage.commit(root / ("LOADING_" + phase + ".json"), "pretrained_loading")
    model.to("cuda")
    model.config.device = "cuda"
    model.train()
    names = [k for k, p in model.named_parameters() if p.requires_grad]
    required = ["model.state_proj.", "model.action_in_proj.", "model.action_out_proj.",
                "model.action_time_mlp_in.", "model.action_time_mlp_out."]
    if not all(any(n.startswith(k) for n in names) for k in required):
        raise ValueError("Required pretrained projections absent from trainable census")
    if not any(".gemma_expert." in k for k in names) or any(".paligemma." in k for k in names):
        raise ValueError("expert-only parameter census mismatch")
    if any(not (".gemma_expert." in n or any(n.startswith(k) for k in required)) for n in names):
        raise ValueError("Unexpected trainable family")
    census = [{"name": k, "shape": list(p.shape), "dtype": str(p.dtype), "numel": p.numel(), "trainable": p.requires_grad}
              for k, p in model.named_parameters()]
    write(root / ("CENSUS_" + phase + ".json"), census)
    hashes = frozen(model)
    identity = dict(contract_sha256=sha(root / "CONTRACT.json"), input_sha256=sha(root / "input/INPUT.json"),
        tokenizer_sha256=sha(root / "TOKENIZER_FILES.json"), base_sha256=asset_lock["weight_sha256"],
        code=contract["source_sha256"], config_sha256=sha(root / "base/config.json"), trainable_order=names)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=2.5e-5, betas=(.9, .95), eps=1e-8, weight_decay=.01, foreach=False, fused=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: .1 + .9*.5*(1+math.cos(math.pi*min(step,3)/3)))
    metrics = []
    cursor = 0
    if phase == "replay":
        checkpoint = root / "checkpoints/step2.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cursor, metrics = restore(model, optimizer, scheduler, saved, identity, hashes)
    else:
        save(root, "step0", model, optimizer, scheduler, 0, identity, hashes, metrics, storage.commit)
    while cursor < 3:
        # A scoped STOP requests a safe boundary; no other owner marker is touched.
        if (root / "STOP").exists():
            save(root, phase + "_paused_" + str(cursor), model, optimizer, scheduler,
                 cursor, identity, hashes, metrics, storage.commit)
            result = {"status": "PAUSED_DURABLE", "optimizer_updates": cursor}
            write(root / ("RESULT_" + phase + ".json"), result)
            storage.commit(root / ("RESULT_" + phase + ".json"), "paused_result")
            return result
        before = {k: tensor_sha(p) for k, p in model.named_parameters() if p.requires_grad}
        batch = proc(source.raw(cursor), "cuda")
        input_hash = {k: tensor_sha(v) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        event(root,phase,"training_forward_entered",logical_update=cursor+1)
        loss, info = model(batch)
        event(root,phase,"training_forward_returned",logical_update=cursor+1,loss=float(loss.detach()))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite true task loss")
        event(root,phase,"backward_entered",logical_update=cursor+1)
        loss.backward()
        event(root,phase,"backward_returned",logical_update=cursor+1)
        grads = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not grads or any(not torch.isfinite(p.grad).all() for p in grads):
            raise ValueError("Missing/nonfinite gradients")
        grad_norm = torch.nn.utils.clip_grad_norm_(grads, 1.)
        if not torch.isfinite(grad_norm) or grad_norm <= 0:
            raise ValueError("Zero/nonfinite gradient norm")
        event(root,phase,"optimizer_step_entered",logical_update=cursor+1)
        optimizer.step()
        event(root,phase,"optimizer_step_returned",logical_update=cursor+1)
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        changed = [k for k, p in model.named_parameters() if p.requires_grad and tensor_sha(p) != before[k]]
        if not changed:
            raise ValueError("No actual trainable parameter change")
        cursor += 1
        metrics.append(dict(update=cursor, phase=phase, anchor=source.manifest["anchors"][cursor-1],
            loss=float(loss.detach()), grad_norm=float(grad_norm), input_hash=input_hash,
            changed_parameters=changed, elapsed_seconds=time.monotonic()-STARTED, **{k:v for k,v in info.items() if k != "loss"}))
        if cursor in (2, 3):
            if frozen(model) != hashes:
                raise ValueError("Frozen parameter/buffer drift")
            save(root, ("replay_step3" if phase == "replay" else "step"+str(cursor)),
                model, optimizer, scheduler, cursor, identity, hashes, metrics, storage.commit)
    result = dict(status="MAIN_3_UPDATES_COMPLETE" if phase == "main" else "REPLAY_1_UPDATE_COMPLETE",
        actual_optimizer_updates=3 if phase == "main" else 1,
        actual_training_forwards=3 if phase == "main" else 1, metrics=metrics,
        formal_training=False, behavior_evaluation=False)
    write(root / ("RESULT_" + phase + ".json"), result)
    storage.commit(root / ("RESULT_" + phase + ".json"), "phase_result")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--phase", choices=("main", "replay"), required=True)
    args = parser.parse_args()
    run(args.root, args.phase)
