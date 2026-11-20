"""Actual LeRobot ACT training with isolated receipts and resumable optimizer state."""
from dataclasses import asdict, dataclass
import io
import math
import random
import time

import numpy as np

from .dataset import ChunkDataset, verify_dataset, verify_sampling_subset_manifest
from .runtime import RunLock, archive_dead_worker_lock, preflight, should_stop, stop_path
from .specs import TaskSpec
from .storage import ROOT, archive_sources, atomic_write, digest, file_hash, identity, inside, read_json, write_json
from .telemetry import progress, durable_elapsed


@dataclass(frozen=True)
class TrainSpec:
    updates: int = 300
    batch_size: int = 2
    learning_rate: float = 0.0001
    seed: int = 84001
    chunk_size: int = 16
    action_steps: int = 4
    dim_model: int = 128
    encoder_layers: int = 2
    max_seconds: int = 600
    checkpoint_every: int = 100
    device: str = "cuda"
    purpose: str = "development_only"
    resource_scope: str = "shared_project"
    sampling_mode: str = "uniform"
    sampler_seed: int | None = None
    movement_threshold: float = 0.2
    movement_window: int = 4
    motion_branch_probability: float = 0.5
    train_subset_manifest: str | None = None

    def __post_init__(self):
        for name in ("updates", "batch_size", "seed", "chunk_size", "action_steps", "dim_model", "encoder_layers", "max_seconds", "checkpoint_every", "movement_window"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name)
        if self.sampler_seed is not None and (type(self.sampler_seed) is not int or self.sampler_seed < 0):
            raise ValueError("sampler_seed")
        if self.sampling_mode not in ("uniform", "motion_balanced"):
            raise ValueError("sampling_mode")
        if self.resource_scope not in ("shared_project", "manipulation_lab"):
            raise ValueError("resource_scope")
        if self.resource_scope == "manipulation_lab" and self.purpose != "development_only":
            raise ValueError("Branch-local resource scope is development_only")
        if self.train_subset_manifest is not None and self.purpose != "development_only":
            raise ValueError("Sampling subset experiments must be development_only")
        if self.sampling_mode == "motion_balanced" and not self.train_subset_manifest:
            raise ValueError("motion_balanced requires a frozen train_subset_manifest")
        if self.train_subset_manifest is not None and (not isinstance(self.train_subset_manifest, str) or not self.train_subset_manifest):
            raise ValueError("train_subset_manifest")
        if not math.isfinite(self.movement_threshold) or not 0 < self.movement_threshold <= 1:
            raise ValueError("movement_threshold")
        if not math.isfinite(self.motion_branch_probability) or not 0 < self.motion_branch_probability < 1:
            raise ValueError("motion_branch_probability")
        if self.purpose not in ("development_only", "research") or self.device not in ("cpu", "cuda"):
            raise ValueError("purpose/device")
        if self.updates > (1000 if self.purpose == "development_only" else 40000) or self.max_seconds > (600 if self.purpose == "development_only" else 86400):
            raise ValueError("Training budget exceeds profile")
        if (self.batch_size > 16 or self.chunk_size > 100 or self.action_steps > self.chunk_size
                or (self.sampling_mode == "motion_balanced" and self.movement_window > self.chunk_size)
                or self.dim_model not in (64, 128, 256, 512) or self.encoder_layers > 4):
            raise ValueError("Unsupported architecture/batch")
        if not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= .01:
            raise ValueError("learning_rate")


def model(spec, image_size):
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.configs.types import FeatureType, PolicyFeature
    cfg = ACTConfig(input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
                                  **{f"observation.images.{c}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, image_size, image_size)) for c in ("cam_top", "cam_side")}},
                    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(4,))},
                    device=spec.device, chunk_size=spec.chunk_size, n_action_steps=spec.action_steps,
                    dim_model=spec.dim_model, n_heads=4, dim_feedforward=spec.dim_model * 4,
                    n_encoder_layers=spec.encoder_layers, n_decoder_layers=1,
                    latent_dim=16, n_vae_encoder_layers=1, pretrained_backbone_weights=None,
                    dropout=0., kl_weight=10., push_to_hub=False)
    return ACTPolicy(cfg).to(spec.device)


def runtime_identity():
    import importlib.metadata as metadata
    import inspect
    from lerobot.policies.act import modeling_act, configuration_act
    return {"versions": {n: metadata.version(n) for n in ("torch", "torchvision", "lerobot", "numpy")},
            "act_sources": {m.__name__: file_hash(inspect.getfile(m)) for m in (modeling_act, configuration_act)},
            "initialization": "random_resnet18_random_act_no_download"}


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def tensor_digest(policy):
    import hashlib
    h = hashlib.sha256()
    for name, value in policy.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng_state():
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def validation(policy, dataset, device):
    import torch
    saved = rng_state()
    total, denominator = 0., 0
    policy.eval()
    try:
        with torch.no_grad():
            for i, row in enumerate(dataset.rows):
                indices = [(i, int(t)) for t in np.linspace(0, row["frames"] - 1, 4)]
                batch = dataset.batch(indices, device)
                prediction = policy.predict_action_chunk(batch)
                mask = (~batch["action_is_pad"]).unsqueeze(-1)
                total += float(((prediction - batch["action"]).abs() * mask).sum())
                denominator += int(mask.sum()) * 4
        return total / denominator
    finally:
        restore_rng(saved)
        policy.train()


def load_checkpoint(path):
    import torch
    path = inside(path)
    receipt = read_json(path / "checkpoint.json")
    if file_hash(path / "state.pt") != receipt["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    # Only locally generated, contained, checksum-verified experiment checkpoints.
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
    if state["identity"] != receipt["identity"] or state["step"] != receipt["step"]:
        raise ValueError("Checkpoint identity mismatch")
    return state


def newest_committed_checkpoint(run, expected_identity):
    """Recover a committed checkpoint even if power failed before LATEST update.

    Incomplete .pending directories are not commits. A corrupt newest committed
    checkpoint is an error, never a reason to silently choose an older model.
    """
    run = inside(run)
    paths = sorted((run / "checkpoints").glob("step_[0-9][0-9][0-9][0-9][0-9][0-9]"))
    if not paths:
        return None
    path = inside(paths[-1])
    state = load_checkpoint(path)
    if state["identity"] != expected_identity or state["step"] != int(path.name.split("_")[1]):
        raise ValueError("Newest committed checkpoint belongs to another run")
    return path, state


def train(run, dataset, spec, *, resume=False, pause_after=None):
    import torch
    run, dataset = inside(run), inside(dataset)
    subset_manifest = None
    subset_manifest_hash = None
    if spec.train_subset_manifest is not None:
        if spec.purpose != "development_only":
            raise ValueError("Subset-based sampling experiments are development_only")
        bundle = verify_dataset(dataset, partitions=("train", "validation"))
        subset_manifest_path = inside(spec.train_subset_manifest)
        subset_manifest, subset_manifest_hash = verify_sampling_subset_manifest(
            subset_manifest_path, dataset, bundle,
            movement_threshold=spec.movement_threshold,
            movement_window=spec.movement_window)
        train_episode_ids = subset_manifest["episode_ids"]
    else:
        bundle = verify_dataset(dataset)
        train_episode_ids = None
    if spec.sampling_mode == "motion_balanced" and spec.train_subset_manifest is None:
        raise ValueError("motion_balanced requires a frozen train subset manifest")
    if spec.purpose == "research" and bundle["purpose"] != "research":
        raise ValueError("Development data cannot enter formal training")
    allowed = ROOT / (".runtime/training" if spec.purpose == "development_only" else "runs/training")
    if allowed not in run.parents:
        raise ValueError("Training run outside its profile root")
    train_data = ChunkDataset(dataset, "train", spec.chunk_size, bundle=bundle, episode_ids=train_episode_ids)
    valid_data = ChunkDataset(dataset, "validation", spec.chunk_size, bundle=bundle)
    sampling_contract = train_data.sampling_contract(
        mode=spec.sampling_mode,
        movement_threshold=spec.movement_threshold,
        movement_window=spec.movement_window,
        motion_branch_probability=spec.motion_branch_probability,
        subset_manifest_sha256=subset_manifest_hash,
        candidate_starts=subset_manifest["candidate_starts"] if subset_manifest is not None else None)
    sampler_seed = spec.sampler_seed if spec.sampler_seed is not None else spec.seed + 1
    sampling_contract = {**sampling_contract, "sampler_seed": sampler_seed}
    ident = {"training": asdict(spec), "dataset": str(dataset), "dataset_sha256": file_hash(dataset / "bundle.json"),
             "training_subset_manifest_sha256": subset_manifest_hash,
             "sampling": sampling_contract,
             "code": identity(TaskSpec(**bundle["task_contract"]["spec"]), True), "runtime": runtime_identity()}
    key = digest(ident)
    if resume:
        prior_manifest = read_json(run / "manifest.json")
        if prior_manifest["identity"] != ident:
            raise ValueError("Training identity/config/data/runtime drift")
        if file_hash(run / "source.zip") != prior_manifest["source_archive_sha256"]:
            raise ValueError("Training source archive changed")
        archive_dead_worker_lock(run)
    with RunLock(run):
        if resume:
            manifest = read_json(run / "manifest.json")
            if manifest["identity"] != ident:
                raise ValueError("Training identity/config/data/runtime drift")
            if file_hash(run / "source.zip") != manifest["source_archive_sha256"]:
                raise ValueError("Training source archive changed")
            if (run / "TRAINING_REPORT.json").exists():
                prior = read_json(run / "TRAINING_REPORT.json")
                if prior["complete"]:
                    state = load_checkpoint(prior["checkpoint"])
                    if state["identity"] != key or state["step"] != spec.updates:
                        raise ValueError("Completed training checkpoint mismatch")
                    return prior
            if stop_path(run).exists():
                stop_path(run).unlink()
        else:
            preflight(render=spec.device == "cuda", scope=spec.resource_scope, run=run)
            run.mkdir(parents=True, exist_ok=False)
            source_hash = archive_sources(run, ident["code"])
            write_json(run / "manifest.json", {"identity": ident, "identity_hash": key, "source_archive_sha256": source_hash})
        if resume and (run / "elapsed.json").exists() and read_json(run / "elapsed.json")["seconds"] >= spec.max_seconds:
            return {"run": str(run), "complete": False, "budget_exhausted": True,
                    "steps": read_json(run / "LATEST.json")["step"], "planned": spec.updates}
        if resume:
            preflight(render=spec.device == "cuda", scope=spec.resource_scope, run=run)
        start = time.monotonic()
        prior_seconds = durable_elapsed(run)
        if should_stop(run, scope=spec.resource_scope):
            progress(run, "train", "PAUSED", 0, spec.updates, elapsed=prior_seconds, budget=spec.max_seconds)
            return {"run": str(run), "complete": False, "paused": True, "steps": 0, "planned": spec.updates}
        progress(run, "train", "LOADING", 0, spec.updates, elapsed=prior_seconds, budget=spec.max_seconds)
        seed_all(spec.seed)
        policy = model(spec, bundle["task_contract"]["spec"]["image_size"])
        optimizer = torch.optim.AdamW(policy.parameters(), lr=spec.learning_rate, weight_decay=1e-4)
        rng = np.random.default_rng(sampler_seed)
        step, elapsed, losses, sample_trace = 0, 0., [], []
        initial_digest = tensor_digest(policy)
        initial_validation = None
        restored = newest_committed_checkpoint(run, key) if resume else None
        if restored:
            _, state = restored
            if state["identity"] != key:
                raise ValueError("Checkpoint belongs to another run")
            policy.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            step, elapsed, losses = state["step"], state["elapsed"], state["losses"]
            if state.get("sampling_contract") != sampling_contract:
                raise ValueError("Checkpoint sampling contract drift")
            sample_trace = state.get("sample_trace", [])
            if len(sample_trace) != state["step"]:
                raise ValueError("Checkpoint sample trace does not align with committed updates")
            if [row.get("update") for row in sample_trace] != list(range(1, state["step"] + 1)):
                raise ValueError("Checkpoint sample trace update sequence is incomplete")
            rng.bit_generator.state = state["sampler"]
            restore_rng(state["rng"])
            initial_digest, initial_validation = state["initial_digest"], state["initial_validation"]
            elapsed = max(elapsed, prior_seconds)
        else:
            elapsed = prior_seconds
            initial_validation = validation(policy, valid_data, spec.device)
        def persist_sampling_trace(status):
            trace_path = run / "SAMPLING_TRACE.json"
            write_json(trace_path, {
                "schema_version": "sampling-trace-v1",
                "status": status,
                "run": str(run),
                "training_identity": key,
                "sampling_contract": sampling_contract,
                "updates_recorded": len(sample_trace),
                "updates": sample_trace,
            }, replace=True)
            return file_hash(trace_path)

        def checkpoint():
            state = {"identity": key, "step": step, "elapsed": elapsed + time.monotonic() - start,
                     "model": policy.state_dict(), "optimizer": optimizer.state_dict(), "sampler": rng.bit_generator.state,
                     "rng": rng_state(), "losses": losses, "sample_trace": sample_trace,
                     "sampling_contract": sampling_contract,
                     "stats": bundle["stats"], "train_spec": asdict(spec),
                     "task_spec": bundle["task_contract"]["spec"], "initial_digest": initial_digest,
                     "initial_validation": initial_validation, "dataset": str(dataset)}
            dest = run / "checkpoints" / f"step_{step:06d}"
            if not dest.exists():
                pending = run / "checkpoints" / f".pending_{step:06d}"
                pending.mkdir(parents=True, exist_ok=False)
                buffer = io.BytesIO()
                torch.save(state, buffer)
                atomic_write(pending / "state.pt", buffer.getvalue())
                write_json(pending / "checkpoint.json", {"identity": key, "step": step, "sha256": file_hash(pending / "state.pt")})
                pending.rename(dest)
            write_json(run / "LATEST.json", {"path": dest.relative_to(run).as_posix(), "step": step}, replace=True)
            write_json(run / "elapsed.json", {"seconds": elapsed + time.monotonic() - start}, replace=True)
            persist_sampling_trace("running")
            progress(run, "train", "RUNNING", step, spec.updates, elapsed=elapsed + time.monotonic() - start,
                     budget=spec.max_seconds, checkpoint=str(dest), loss=losses[-1]["loss"] if losses else None)
            return dest

        try:
            if not restored:
                checkpoint()
            policy.train()
            while step < spec.updates and elapsed + time.monotonic() - start < spec.max_seconds and not should_stop(run, scope=spec.resource_scope):
                indices, selected = train_data.sample(rng, spec.batch_size,
                    sampling_contract=sampling_contract, return_trace=True)
                optimizer.zero_grad(set_to_none=True)
                loss, details = policy(train_data.batch(indices, spec.device))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite ACT loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10., error_if_nonfinite=True)
                optimizer.step()
                step += 1
                sample_trace.append({"update": step, "samples": selected})
                losses.append({"step": step, "loss": float(loss.detach()), "grad_norm": float(norm), "sample_digest": digest(indices)})
                if step % 10 == 0:
                    progress(run, "train", "RUNNING", step, spec.updates, elapsed=elapsed + time.monotonic() - start,
                             budget=spec.max_seconds, loss=losses[-1]["loss"], grad_norm=losses[-1]["grad_norm"])
                if step % spec.checkpoint_every == 0:
                    checkpoint()
                    print(f"ACT update {step}/{spec.updates}: loss={losses[-1]['loss']:.6f}", flush=True)
                if pause_after is not None and step == pause_after:
                    write_json(stop_path(run), {"reason": "training recovery probe"})
            dest = checkpoint()
        except Exception as exc:
            persist_sampling_trace("failed")
            progress(run, "train", "FAILED", step, spec.updates, elapsed=elapsed + time.monotonic() - start,
                     budget=spec.max_seconds, error=str(exc))
            write_json(run / "FAILURE.json", {"type": type(exc).__name__, "message": str(exc), "step": step}, replace=True)
            raise
        finally:
            write_json(run / "elapsed.json", {"seconds": elapsed + time.monotonic() - start}, replace=True)
        final_validation = validation(policy, valid_data, spec.device)
        result = {"run": str(run), "steps": step, "planned": spec.updates, "complete": step == spec.updates,
                  "purpose": spec.purpose, "seconds": elapsed + time.monotonic() - start,
                  "initial_validation_l1": initial_validation, "final_validation_l1": final_validation,
                  "parameters_changed": tensor_digest(policy) != initial_digest,
                  "model_digest": tensor_digest(policy), "checkpoint": str(dest),
                  "sampling_mode": spec.sampling_mode, "sampling_contract_sha256": digest(sampling_contract),
                  "sampling_contract": sampling_contract,
                  "training_subset_manifest_sha256": subset_manifest_hash,
                  "sampling_trace": str(run / "SAMPLING_TRACE.json"),
                  "closed_loop_learning": "not assessed by training loss",
                  "resource_scope": spec.resource_scope,
                  "paused": should_stop(run, scope=spec.resource_scope)}
        result["sampling_trace_sha256"] = persist_sampling_trace("complete" if result["complete"] else "partial")
        write_json(run / "TRAINING_REPORT.json", result, replace=True)
        write_json(run / "elapsed.json", {"seconds": result["seconds"]}, replace=True)
        progress(run, "train", "COMPLETE" if result["complete"] else "PAUSED" if result["paused"] else "BUDGET_EXHAUSTED",
                 step, spec.updates, elapsed=result["seconds"], budget=spec.max_seconds,
                 loss=losses[-1]["loss"] if losses else None, checkpoint=str(dest), validation_l1=final_validation)
        return result
