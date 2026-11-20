"""One fixed lower-rate child; original parent rate and bindings stay intact."""
from __future__ import annotations

import copy
from hashlib import sha256
import io
from pathlib import Path
import time

import numpy as np
import torch

from .bottleneck_training import (_checkpoint, _move_optimizer, _trainable,
                                 frozen_fingerprint, restore_trainable)

PARENT_LEARNING_RATE = 3e-4
CHILD_LEARNING_RATE = 3e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bytes_proof(body):
    return dict(bytes=len(body), sha256=sha256(body).hexdigest())


def _validate_rng(payload, device):
    cpu, cuda = payload["torch_cpu_rng"], payload["torch_cuda_rng"]
    require(isinstance(cuda, list) and bool(cuda) == (device.type == "cuda"), "child CPU/CUDA RNG topology differs")
    if cuda:
        require(torch.cuda.is_available() and len(cuda) == torch.cuda.device_count(), "child CUDA device count differs")
    for value in [cpu, *cuda]:
        require(isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dtype == torch.uint8
                and value.ndim == 1 and value.numel() > 0, "invalid saved RNG state")


def _check_sampler(payload, indices, seed, presentations):
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(indices)
    epochs, cursor = divmod(presentations, len(indices))
    for _ in range(epochs):
        permutation = rng.permutation(indices)
    require(np.array_equal(payload["sampler_permutation"], permutation)
            and payload["sampler_cursor"] == cursor and payload["numpy_rng"] == rng.bit_generator.state,
            "saved sampler history differs")


def continue_endpoint(model, data, train_indices, parent_body, identity, checkpoint_dir, *,
                      expected_parent_updates=1000, total_additional_updates=500, checkpoint_every=250,
                      stop_path=None, deadline=None, resume_path=None, on_boundary=None, on_update=None, on_attempt=None):
    """Continue from exactly pinned parent or explicit child, saving every boundary.

    ``on_boundary(child_step, checkpoint_path)`` may perform deterministic readouts.
    All optimizer/sampler/RNG state is saved before the callback. The callback's
    RNG changes are isolated; subsequent optimization always resumes that state.
    This function performs no native policy query, rollout or data generation.
    """
    for key in ("contract_id", "parent_source_contract_id", "input_sha256", "arm", "seed", "parent_checkpoint_proof"):
        require(key in identity, f"missing child identity {key}")
    require(bytes_proof(parent_body) == identity["parent_checkpoint_proof"], "immutable parent checkpoint pin differs")
    require(type(expected_parent_updates) is int and expected_parent_updates > 0
            and type(total_additional_updates) is int and total_additional_updates > 0
            and type(checkpoint_every) is int and checkpoint_every > 0, "positive fixed child budget required")
    indices = np.asarray(train_indices, dtype=np.int64)
    require(indices.ndim == 1 and len(indices) > 0 and len(set(indices.tolist())) == len(indices), "unique train indices required")
    require(set(data) == {"features", "states", "labels"} and all(torch.is_tensor(value) for value in data.values()),
            "production tensor data required")
    n = len(data["labels"])
    require(data["features"].ndim == 6 and data["features"].shape[:4] == (n,2,2,512)
            and data["states"].shape == (n,2,5) and data["labels"].shape == (n,6,2)
            and indices.min() >= 0 and indices.max() < n, "production data ABI differs")
    parent = torch.load(io.BytesIO(parent_body), map_location="cpu", weights_only=False)
    expected_binding = dict(identity=dict(contract_id=identity["parent_source_contract_id"],
        input_sha256=identity["input_sha256"], arm=identity["arm"], seed=identity["seed"]),
        total_updates=expected_parent_updates, batch_size=16, indices_sha256=sha256(indices.tobytes()).hexdigest(),
        optimizer="AdamW", lr=3e-4, weight_decay=0., smooth_l1_beta=.02, grad_clip=10.)
    require(parent["schema"] == "ab-b-bottleneck-training-v1" and parent["binding"] == expected_binding
            and parent["step"] == expected_parent_updates and parent["presentations"] == expected_parent_updates*16,
            "immutable production parent binding or dose differs")
    binding = dict(identity=copy.deepcopy(identity), parent_binding=copy.deepcopy(expected_binding),
                   parent_step=expected_parent_updates, total_additional_updates=total_additional_updates,
                   batch_size=16, checkpoint_every=checkpoint_every,
                   indices_sha256=sha256(indices.tobytes()).hexdigest(), optimizer="AdamW", lr=CHILD_LEARNING_RATE,
                   weight_decay=0., smooth_l1_beta=.02, grad_clip=10.)
    directory = Path(checkpoint_dir)
    require(resume_path is not None or not directory.exists() or not any(directory.iterdir()),
            "existing child directory requires explicit resume")
    payload = parent
    step = 0
    if resume_path is not None:
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        require(payload["schema"] == "ab-b-lr-child-training-v1" and payload["binding"] == binding,
                "child resume binding differs")
        step = payload["child_step"]
        require(type(step) is int and 0 <= step <= total_additional_updates and payload["step"] == step
                and payload["cumulative_step"] == expected_parent_updates+step
                and payload["additional_presentations"] == step*16
                and payload["presentations"] == (expected_parent_updates+step)*16,
                "child resume dose differs")
    parameters = _trainable(model)
    require(bool(parameters), "no trainable child parameters")
    device = next(iter(parameters.values())).device
    require(all(value.device == device for value in model.parameters()), "child model devices differ")
    _validate_rng(payload, device)
    _check_sampler(payload, indices, identity["seed"], (expected_parent_updates+step)*16)
    restore_trainable(model, payload)
    fingerprint = frozen_fingerprint(model)
    optimizer = torch.optim.AdamW(parameters.values(), lr=3e-4, weight_decay=0.)
    optimizer.load_state_dict(copy.deepcopy(payload["optimizer"]))
    _move_optimizer(optimizer, device)
    group, = optimizer.param_groups
    expected_saved_rate = PARENT_LEARNING_RATE if resume_path is None else CHILD_LEARNING_RATE
    require(group["lr"] == expected_saved_rate and group["weight_decay"] == 0. and len(optimizer.state) == len(parameters),
            "saved AdamW learning rate or state differs")
    for value, state in optimizer.state.items():
        require(state["step"].item() == expected_parent_updates+step
                and all(state[key].shape == value.shape and torch.isfinite(state[key]).all().item()
                        for key in ("exp_avg", "exp_avg_sq")), "parent AdamW moments or step differs")
    # Loading retains every original moment/counter. Only this explicit child
    # intervention changes a group field, after checking the saved parent rate.
    if resume_path is None:
        group["lr"] = CHILD_LEARNING_RATE
    sampler = np.random.default_rng()
    sampler.bit_generator.state = copy.deepcopy(payload["numpy_rng"])
    permutation = np.asarray(payload["sampler_permutation"], dtype=np.int64).copy()
    cursor, loss_value = payload["sampler_cursor"], payload["loss"]
    torch.set_rng_state(payload["torch_cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(payload["torch_cuda_rng"])
    model.train()
    last_checkpoint = str(Path(resume_path).resolve()) if resume_path else None

    def save():
        require(frozen_fingerprint(model) == fingerprint, "frozen model changed during child training")
        saved = dict(schema="ab-b-lr-child-training-v1", binding=copy.deepcopy(binding),
            frozen_fingerprint=fingerprint,
            trainable={name:value.detach().cpu().clone() for name,value in parameters.items()},
            optimizer=optimizer.state_dict(), step=step, child_step=step,
            cumulative_step=expected_parent_updates+step, additional_presentations=step*16,
            presentations=(expected_parent_updates+step)*16, sampler_permutation=permutation.copy(),
            sampler_cursor=cursor, numpy_rng=copy.deepcopy(sampler.bit_generator.state),
            torch_cpu_rng=torch.get_rng_state(), torch_cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            loss=loss_value)
        return _checkpoint(directory, saved)

    def result(status):
        return dict(status=status, child_step=step, cumulative_step=expected_parent_updates+step,
                    additional_presentations=step*16, checkpoint_path=last_checkpoint,
                    parent_checkpoint_proof=identity["parent_checkpoint_proof"], child_binding=binding,
                    learning_rate=CHILD_LEARNING_RATE)

    while step < total_additional_updates:
        if (deadline is not None and time.monotonic() >= deadline) or (stop_path is not None and Path(stop_path).exists()):
            last_checkpoint = save()
            return result("PAUSED")
        batch = []
        while len(batch) < 16:
            take = min(16-len(batch), len(permutation)-cursor)
            batch.extend(permutation[cursor:cursor+take].tolist())
            cursor += take
            if cursor == len(permutation):
                permutation, cursor = sampler.permutation(indices), 0
        def select(name):
            value = data[name]
            return value.index_select(0, torch.tensor(batch, device=value.device)).to(device)
        if on_attempt is not None:
            on_attempt(step+1)
        optimizer.zero_grad(set_to_none=True)
        predictions = model.forward_cached(select("features"), select("states"))
        labels = (select("labels")-model.minimum)/model.span*2-1
        loss = torch.nn.functional.smooth_l1_loss(predictions, labels, beta=.02)
        require(torch.isfinite(loss).item(), "nonfinite child loss")
        loss.backward()
        require(not any(value.grad is not None for value in model.parameters() if not value.requires_grad),
                "frozen model accumulated child gradients")
        torch.nn.utils.clip_grad_norm_(list(parameters.values()), 10., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        loss_value = float(loss.detach().cpu())
        if on_update is not None:
            on_update(step)
        if step % checkpoint_every == 0 or step == total_additional_updates:
            last_checkpoint = save()
            if on_boundary is not None:
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else []
                try:
                    on_boundary(step, last_checkpoint)
                finally:
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng:
                        torch.cuda.set_rng_state_all(cuda_rng)
                    model.train()
    return result("COMPLETE")
