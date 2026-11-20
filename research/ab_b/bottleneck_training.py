"""Fixed-dose, explicit-checkpoint training for the three bottleneck arms."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
import torch


def _digest_tensors(items):
    digest = hashlib.sha256()
    for name, value in sorted(items):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _trainable(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def frozen_fingerprint(model):
    return _digest_tensors([(name, value) for name, value in model.named_parameters() if not value.requires_grad]
                           + [("buffer:" + name, value) for name, value in model.named_buffers()])


def restore_trainable(model, payload):
    """Load only trained parameters, refusing a different frozen reference."""
    if frozen_fingerprint(model) != payload["frozen_fingerprint"]:
        raise ValueError("frozen encoder/normalization identity differs")
    parameters = _trainable(model)
    if set(parameters) != set(payload["trainable"]):
        raise ValueError("trainable parameter names differ")
    with torch.no_grad():
        for name, value in parameters.items():
            saved = payload["trainable"][name]
            if saved.shape != value.shape or saved.dtype != value.dtype:
                raise ValueError("trainable shape/dtype differs")
        for name, value in parameters.items():
            value.copy_(payload["trainable"][name].to(value.device))
    return model


def _atomic_json(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _checkpoint(directory, payload):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"step_{payload['step']:06d}_{uuid.uuid4().hex}.pt"
    temporary = path.with_suffix(".tmp")
    with temporary.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    # A durable checkpoint exists before advancing either pointer. Keep all old
    # checkpoint files: a torn pointer transition cannot destroy their bytes.
    pointer = directory / "LATEST.json"
    if pointer.exists():
        previous = json.loads(pointer.read_text(encoding="utf8"))
        _atomic_json(directory / "PREVIOUS.json", previous)
    _atomic_json(pointer, {"path": path.name, "step": payload["step"],
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return str(path.resolve())


def _move_optimizer(optimizer, device):
    def move(value):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, list):
            return [move(item) for item in value]
        if isinstance(value, tuple):
            return tuple(move(item) for item in value)
        return value
    for parameter, state in optimizer.state.items():
        # Non-capturable AdamW's scalar step is intentionally hosted on CPU.
        optimizer.state[parameter] = {key: value if key == "step" else move(value)
                                      for key, value in state.items()}


def train_endpoint(model, data, train_indices, checkpoint_dir, identity, *, total_updates=1000,
                   stop_path=None, deadline=None, checkpoint_every=100, resume_path=None):
    """Train on physical labels; pause only at complete optimizer-step boundaries.

    data keys: features [N,2,2,512,h,w], states [N,2,5], labels [N,6,2].
    identity must bind contract_id/input_sha256/arm/seed; optional sampler_seed
    defaults to seed. deadline is an absolute time.monotonic() deadline.
    LATEST/PREVIOUS are informational pointers; resume_path is the exact .pt.
    The caller owns the run's unique writer and cumulative external time budget.
    """
    for key in ("contract_id", "input_sha256", "arm", "seed"):
        if key not in identity:
            raise ValueError(f"missing training identity: {key}")
    if type(total_updates) is not int or total_updates < 1 or checkpoint_every < 1:
        raise ValueError("fixed positive update/checkpoint budget required")
    indices = np.asarray(train_indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0 or len(set(indices.tolist())) != len(indices):
        raise ValueError("unique nonempty training indices required")
    if set(data) != {"features", "states", "labels"} or not all(torch.is_tensor(x) for x in data.values()):
        raise ValueError("expected features/states/labels tensor data")
    n = len(data["labels"])
    if (data["features"].ndim != 6 or data["features"].shape[:4] != (n, 2, 2, 512)
            or data["states"].shape != (n, 2, 5)
            or data["labels"].shape != (n, 6, 2) or indices.min() < 0 or indices.max() >= n):
        raise ValueError("data shapes or training index bounds differ")
    directory = Path(checkpoint_dir)
    if resume_path is None and directory.exists() and any(directory.iterdir()):
        raise ValueError("existing checkpoint directory requires explicit resume")
    parameters = _trainable(model)
    if not parameters:
        raise ValueError("no trainable parameters")
    device = next(iter(parameters.values())).device
    if any(value.device != device for value in model.parameters()):
        raise ValueError("model parameters must share a target device")
    fingerprint = frozen_fingerprint(model)
    binding = dict(identity=identity, total_updates=total_updates, batch_size=16,
                   indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                   optimizer="AdamW", lr=3e-4, weight_decay=0., smooth_l1_beta=.02, grad_clip=10.)
    optimizer = torch.optim.AdamW(parameters.values(), lr=3e-4, weight_decay=0.)
    sampler = np.random.default_rng(identity.get("sampler_seed", identity["seed"]))
    permutation = sampler.permutation(indices)
    cursor = step = presentations = 0
    loss_value = None
    last_checkpoint = None
    model.train()
    if resume_path is not None:
        # Checkpoints are trusted local artifacts, never arbitrary user pickles.
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if payload["schema"] != "ab-b-bottleneck-training-v1" or payload["binding"] != binding:
            raise ValueError("resume contract/input/arm/seed or fixed budget differs")
        if payload["frozen_fingerprint"] != fingerprint:
            raise ValueError("resume frozen encoder differs")
        cuda_rng = payload["torch_cuda_rng"]
        if bool(cuda_rng) != (device.type == "cuda"):
            raise ValueError("resume cannot silently change CPU/CUDA device type")
        if cuda_rng and (not torch.cuda.is_available() or len(cuda_rng) != torch.cuda.device_count()):
            raise ValueError("resume CUDA RNG topology differs")
        step, presentations = payload["step"], payload["presentations"]
        if not 0 <= step <= total_updates or presentations != 16 * step:
            raise ValueError("resume update/presentation accounting differs")
        permutation = np.asarray(payload["sampler_permutation"], dtype=np.int64)
        cursor = payload["sampler_cursor"]
        if sorted(permutation.tolist()) != sorted(indices.tolist()) or not 0 <= cursor <= len(indices):
            raise ValueError("resume sampler permutation/cursor differs")
        restore_trainable(model, payload)
        optimizer.load_state_dict(payload["optimizer"])
        _move_optimizer(optimizer, device)
        sampler.bit_generator.state = payload["numpy_rng"]
        torch.set_rng_state(payload["torch_cpu_rng"])
        if cuda_rng:
            torch.cuda.set_rng_state_all(cuda_rng)
        loss_value = payload["loss"]
        last_checkpoint = str(Path(resume_path).resolve())

    def save():
        if frozen_fingerprint(model) != fingerprint:
            raise ValueError("frozen model changed during training")
        payload = dict(schema="ab-b-bottleneck-training-v1", binding=binding,
                       frozen_fingerprint=fingerprint,
                       trainable={name: value.detach().cpu().clone() for name, value in parameters.items()},
                       optimizer=optimizer.state_dict(), step=step, presentations=presentations,
                       sampler_permutation=permutation.copy(), sampler_cursor=cursor,
                       numpy_rng=sampler.bit_generator.state, torch_cpu_rng=torch.get_rng_state(),
                       torch_cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                       loss=loss_value)
        return _checkpoint(directory, payload)

    while step < total_updates:
        if ((stop_path is not None and Path(stop_path).exists())
                or (deadline is not None and time.monotonic() >= deadline)):
            last_checkpoint = save()
            return dict(status="PAUSED", step=step, presentations=presentations,
                        loss=loss_value, checkpoint_path=last_checkpoint)
        batch = []
        while len(batch) < 16:
            take = min(16 - len(batch), len(permutation) - cursor)
            batch.extend(permutation[cursor:cursor + take].tolist())
            cursor += take
            if cursor == len(permutation):
                permutation, cursor = sampler.permutation(indices), 0
        def select(name):
            tensor = data[name]
            return tensor.index_select(0, torch.tensor(batch, device=tensor.device)).to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model.forward_cached(select("features"), select("states"))
        labels = (select("labels") - model.minimum) / model.span * 2 - 1
        loss = torch.nn.functional.smooth_l1_loss(output, labels, beta=.02)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        if any(value.grad is not None for value in model.parameters() if not value.requires_grad):
            raise ValueError("frozen model accumulated gradients")
        torch.nn.utils.clip_grad_norm_(list(parameters.values()), 10., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        presentations += 16
        loss_value = float(loss.detach().cpu())
        if step % checkpoint_every == 0 or step == total_updates:
            last_checkpoint = save()
    return dict(status="COMPLETE", step=step, presentations=presentations,
                loss=loss_value, checkpoint_path=last_checkpoint)
