"""Actual LeRobot ACT training with isolated receipts and resumable optimizer state."""
from dataclasses import asdict, dataclass
import io
import math
import os
import random
import time

import numpy as np

from .budget import (BUDGET_CONTRACT_VERSION, DEFAULT_FINALIZATION_RESERVE_SECONDS,
                     DEFAULT_INITIALIZATION_RESERVE_SECONDS, DEFAULT_STEP_ADMISSION_RESERVE_SECONDS,
                     BudgetSession, budget_contract, recover_budget_state)
from .dataset import (DOSE_MANIFEST_SCHEMA, PHASE_FRAME_SUBSET_SCHEMA, PHASE_FRAME_SUBSET_SCHEMA_V2,
                      SAMPLING_SUBSET_SCHEMA, TASK_REFERENCE_CONTRACTS, ChunkDataset,
                      task_reference_contract, verify_dataset,
                      verify_dose_manifest, verify_phase_frame_subset_manifest,
                      verify_phase_frame_subset_manifest_v2, verify_sampling_subset_manifest)
from .runtime import (RunLock, archive_dead_worker_lock, preflight,
                     require_dedicated_gpu, should_stop, stop_path)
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
    budget_contract_version: int = BUDGET_CONTRACT_VERSION
    initialization_reserve_seconds: float = DEFAULT_INITIALIZATION_RESERVE_SECONDS
    step_admission_reserve_seconds: float = DEFAULT_STEP_ADMISSION_RESERVE_SECONDS
    finalization_reserve_seconds: float = DEFAULT_FINALIZATION_RESERVE_SECONDS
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
    train_episode_manifest: str | None = None
    task_reference: str | None = None
    control_memory: str | None = None
    #: Single-factor knob for C_BASELINE_COMPETENCE_V2. None keeps the historical random ResNet-18
    #: initialisation byte-for-byte; a torchvision weight name requests that fixed initialisation.
    #: Validated below, recorded in the spec digest, and never downloaded implicitly.
    pretrained_backbone_weights: str | None = None

    def __post_init__(self):
        for name in ("updates", "batch_size", "seed", "chunk_size", "action_steps", "dim_model", "encoder_layers", "max_seconds", "checkpoint_every", "movement_window"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name)
        if self.sampler_seed is not None and (type(self.sampler_seed) is not int or self.sampler_seed < 0):
            raise ValueError("sampler_seed")
        budget_contract(self)
        if self.sampling_mode not in ("uniform", "motion_balanced", "phase_balanced"):
            raise ValueError("sampling_mode")
        if self.resource_scope not in ("shared_project", "manipulation_lab"):
            raise ValueError("resource_scope")
        if self.resource_scope == "manipulation_lab" and self.purpose != "development_only":
            raise ValueError("Branch-local resource scope is development_only")
        # Frozen sampling manifests are allowed under research purpose (A1
        # placement arm, 20260927): the manifest schema is verified at load
        # time either way, so the contract guarantee is the verification, not
        # the purpose label. Dose manifests stay development_only.
        if self.sampling_mode in ("motion_balanced", "phase_balanced") and not self.train_subset_manifest:
            raise ValueError(f"{self.sampling_mode} requires a frozen train_subset_manifest")
        if self.task_reference is not None and self.task_reference not in TASK_REFERENCE_CONTRACTS:
            raise ValueError("task_reference")
        if self.control_memory is not None:
            from .control_memory import MODES
            if self.control_memory not in MODES or self.task_reference != 'goal_position_v1':
                raise ValueError('Control memory requires goal_position_v1')
        if self.pretrained_backbone_weights is not None:
            # Fail closed on a typo: an unresolvable weight name would silently fall back to a
            # random backbone and destroy the single-factor claim.
            from torchvision.models import ResNet18_Weights
            allowed = {weight.name for weight in ResNet18_Weights} | {
                f"ResNet18_Weights.{weight.name}" for weight in ResNet18_Weights}
            if str(self.pretrained_backbone_weights) not in allowed:
                raise ValueError(
                    "pretrained_backbone_weights must be a torchvision ResNet18 weight name")
        if self.train_episode_manifest is not None and self.purpose != "development_only":
            raise ValueError("Dose-controlled experiments must be development_only")
        # Task-reference channels are validated against TASK_REFERENCE_CONTRACTS
        # regardless of purpose: the exposure ladder reproduces the frozen M1
        # recipe (goal_position_v1) at research budgets, and the contract table
        # already refuses unknown channels for both purposes.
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
    state_shape = ((6 + sum(TASK_REFERENCE_CONTRACTS[spec.task_reference]["shape"]))
                   if spec.task_reference is not None else 6,)
    if spec.control_memory is not None:
        state_shape = (state_shape[0] + 3,)
    inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=state_shape),
              **{f"observation.images.{c}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, image_size, image_size)) for c in ("cam_top", "cam_side")}}
    if spec.task_reference is not None:
        contract = TASK_REFERENCE_CONTRACTS[spec.task_reference]
        if contract.get("concat_into") != "observation.state":
            raise ValueError("Only concatenated task references are supported by this policy")
    cfg = ACTConfig(input_features=inputs,
                    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(4,))},
                    device=spec.device, chunk_size=spec.chunk_size, n_action_steps=spec.action_steps,
                    dim_model=spec.dim_model, n_heads=4, dim_feedforward=spec.dim_model * 4,
                    n_encoder_layers=spec.encoder_layers, n_decoder_layers=1,
                    latent_dim=16, n_vae_encoder_layers=1,
                    pretrained_backbone_weights=spec.pretrained_backbone_weights,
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


def train(run, dataset, spec, *, resume=False, pause_after=None, _monotonic_clock=None, _wall_clock=None):
    import torch
    import psutil
    run, dataset = inside(run), inside(dataset)
    worker_created_epoch = psutil.Process().create_time()
    subset_manifest = None
    subset_manifest_hash = None
    if spec.train_subset_manifest is not None:
        bundle = verify_dataset(dataset, partitions=("train", "validation"))
        subset_manifest_path = inside(spec.train_subset_manifest)
        subset_preview = read_json(subset_manifest_path)
        manifest_schema = subset_preview.get("schema_version")
        expected_schema = (PHASE_FRAME_SUBSET_SCHEMA if spec.sampling_mode == "phase_balanced"
                           else SAMPLING_SUBSET_SCHEMA)
        if manifest_schema not in (expected_schema, PHASE_FRAME_SUBSET_SCHEMA_V2):
            raise ValueError(f"Subset manifest schema {manifest_schema} does not match "
                             f"sampling mode {spec.sampling_mode}")
        if manifest_schema == PHASE_FRAME_SUBSET_SCHEMA_V2:
            subset_manifest, subset_manifest_hash = verify_phase_frame_subset_manifest_v2(
                subset_manifest_path, dataset, bundle,
                window=spec.movement_window)
        elif manifest_schema == PHASE_FRAME_SUBSET_SCHEMA:
            subset_manifest, subset_manifest_hash = verify_phase_frame_subset_manifest(
                subset_manifest_path, dataset, bundle,
                window=spec.movement_window)
        else:
            subset_manifest, subset_manifest_hash = verify_sampling_subset_manifest(
                subset_manifest_path, dataset, bundle,
                movement_threshold=spec.movement_threshold,
                movement_window=spec.movement_window)
        train_episode_ids = subset_manifest["episode_ids"]
    else:
        bundle = verify_dataset(dataset, partitions=("train", "validation") if spec.control_memory is not None else None)
        train_episode_ids = None
    dose_manifest = dose_manifest_hash = None
    if spec.train_episode_manifest is not None:
        dose_manifest, dose_manifest_hash = verify_dose_manifest(
            spec.train_episode_manifest, dataset, bundle)
        selected = list(dose_manifest["episode_ids"])
        if spec.train_subset_manifest is not None:
            overlap = set(selected) & set(subset_manifest["episode_ids"])
            if not overlap:
                raise ValueError("Dose and sampling subsets are disjoint")
            selected = sorted(overlap)
        train_episode_ids = selected
    if spec.sampling_mode in ("motion_balanced", "phase_balanced") and spec.train_subset_manifest is None:
        raise ValueError(f"{spec.sampling_mode} requires a frozen train subset manifest")
    if spec.purpose == "research" and bundle["purpose"] != "research":
        raise ValueError("Development data cannot enter formal training")
    allowed = ROOT / (".runtime/training" if spec.purpose == "development_only" else "runs/training")
    if allowed not in run.parents:
        raise ValueError("Training run outside its profile root")
    train_data = ChunkDataset(dataset, "train", spec.chunk_size, bundle=bundle,
                             episode_ids=train_episode_ids, task_reference=spec.task_reference,
                             control_memory=spec.control_memory)
    valid_data = ChunkDataset(dataset, "validation", spec.chunk_size, bundle=bundle,
                            task_reference=spec.task_reference, control_memory=spec.control_memory)
    sampling_contract = train_data.sampling_contract(
        mode=spec.sampling_mode,
        movement_threshold=spec.movement_threshold,
        movement_window=spec.movement_window,
        motion_branch_probability=spec.motion_branch_probability,
        subset_manifest_sha256=subset_manifest_hash,
        candidate_starts=subset_manifest["candidate_starts"] if subset_manifest is not None else None,
        phases=subset_manifest.get("phases", ("lower", "release")) if subset_manifest is not None else ("lower", "release"))
    sampler_seed = spec.sampler_seed if spec.sampler_seed is not None else spec.seed + 1
    sampling_contract = {**sampling_contract, "sampler_seed": sampler_seed}
    gpu = require_dedicated_gpu(spec.device)
    ident = {"training": asdict(spec), "dataset": str(dataset), "dataset_sha256": file_hash(dataset / "bundle.json"),
             "training_subset_manifest_sha256": subset_manifest_hash,
             "training_dose_manifest_sha256": dose_manifest_hash,
             "sampling": sampling_contract,
             "code": identity(TaskSpec(**bundle["task_contract"]["spec"]), True),
             "runtime": runtime_identity(), "gpu": gpu}
    key = digest(ident)
    contract = budget_contract(spec)
    if resume:
        prior_manifest = read_json(run / "manifest.json")
        if prior_manifest["identity"] != ident:
            raise ValueError("Training identity/config/data/runtime drift")
        if prior_manifest.get("budget_contract") != contract:
            raise ValueError("Training budget contract drift or missing v2 contract")
        if file_hash(run / "source.zip") != prior_manifest["source_archive_sha256"]:
            raise ValueError("Training source archive changed")
        archive_dead_worker_lock(run)

    with RunLock(run):
        if resume:
            manifest = read_json(run / "manifest.json")
            if manifest["identity"] != ident:
                raise ValueError("Training identity/config/data/runtime drift")
            if manifest.get("budget_contract") != contract:
                raise ValueError("Training budget contract drift or missing v2 contract")
            if file_hash(run / "source.zip") != manifest["source_archive_sha256"]:
                raise ValueError("Training source archive changed")
            if (run / "TRAINING_REPORT.json").exists():
                prior_report = read_json(run / "TRAINING_REPORT.json")
                if prior_report.get("complete"):
                    state = load_checkpoint(prior_report["checkpoint"])
                    if state["identity"] != key or state["step"] != spec.updates:
                        raise ValueError("Completed training checkpoint mismatch")
                    return prior_report
            if stop_path(run).exists():
                stop_path(run).unlink()
            preflight(render=spec.device == "cuda", scope=spec.resource_scope, run=run)
            ledger = read_json(run / "BUDGET_LEDGER.json")
            progress_row = read_json(run / "progress.json") if (run / "progress.json").exists() else None
            wall_clock = _wall_clock or time.time
            recovered = recover_budget_state(
                ledger, contract, durable_active_seconds=durable_elapsed(run),
                progress=progress_row, now_epoch=wall_clock())
            prior_active = recovered["prior_active_seconds"]
            if prior_active >= spec.max_seconds:
                raise ValueError("Active-time cap is spent; this training run cannot be resumed")
            run_started_epoch = recovered["run_started_at_epoch"]
            stage_seconds = recovered["stage_seconds"]
            sessions = recovered["sessions"]
        else:
            preflight(render=spec.device == "cuda", scope=spec.resource_scope, run=run)
            run.mkdir(parents=True, exist_ok=False)
            source_hash = archive_sources(run, ident["code"])
            write_json(run / "manifest.json", {
                "identity": ident, "identity_hash": key, "source_archive_sha256": source_hash,
                "budget_contract": contract,
            })
            prior_active, stage_seconds, sessions = 0.0, {}, []
            run_started_epoch = worker_created_epoch
            wall_clock = _wall_clock or time.time

        monotonic_clock = _monotonic_clock or time.monotonic
        session = BudgetSession(
            contract, prior_active_seconds=prior_active, run_started_at_epoch=run_started_epoch,
            stage_seconds=stage_seconds, monotonic_clock=monotonic_clock, wall_clock=wall_clock)
        session_started_epoch = wall_clock()
        sessions.append({
            "pid": os.getpid(), "process_created_at_epoch": worker_created_epoch,
            "active_started_at_epoch": session_started_epoch,
            "active_seconds_at_start": prior_active, "active_seconds_at_last_write": prior_active,
            "status": "RUNNING",
        })

        def write_ledger(status):
            now = wall_clock()
            elapsed_seconds = session.elapsed()
            current = sessions[-1]
            current.update(active_seconds_at_last_write=elapsed_seconds,
                           last_updated_at_epoch=now, status=status)
            if status != "RUNNING":
                current["ended_at_epoch"] = now
            row = session.snapshot(status=status, updated_at_epoch=now)
            row["sessions"] = [dict(item) for item in sessions]
            row["budget_events"] = [dict(item) for item in budget_events]
            row["recovery_gap_upper_bound_seconds"] = recovered["recovery_gap_upper_bound_seconds"] if resume else 0.0
            row["reconciled_durable_elapsed_seconds"] = recovered["reconciled_durable_elapsed_seconds"] if resume else 0.0
            write_json(run / "BUDGET_LEDGER.json", row, replace=True)
            write_json(run / "elapsed.json", {
                "seconds": elapsed_seconds, "active_total_seconds": elapsed_seconds,
                "wall_seconds": row["wall_seconds"], "budget_contract_version": BUDGET_CONTRACT_VERSION,
                "status": status,
            }, replace=True)
            return row

        def publish(status, progress_status, done, **details):
            row = write_ledger(status)
            progress(
                run, "train", progress_status, done, spec.updates,
                elapsed=row["active_total_seconds"], budget=spec.max_seconds,
                active_total_seconds=row["active_total_seconds"], wall_seconds=row["wall_seconds"],
                budget_contract_version=BUDGET_CONTRACT_VERSION, budget_status=status,
                budget_compliant=row["active_total_seconds"] <= spec.max_seconds,
                stage_seconds=row["stage_seconds"], **details)
            return row

        step, losses, sample_trace = 0, [], []
        budget_events = recovered["budget_events"] if resume else []
        initial_digest, initial_validation = None, None
        final_validation, final_validation_skip_reason = None, None
        # Periodic validation L1 at the initial step and every checkpoint
        # boundary: the convergence-mode (plateau) alarm signal.
        validation_history = []
        policy = optimizer = rng = None
        restored = None

        def persist_sampling_trace(status):
            trace_path = run / "SAMPLING_TRACE.json"
            write_json(trace_path, {
                "schema_version": "sampling-trace-v1", "status": status,
                "run": str(run), "training_identity": key,
                "sampling_contract": sampling_contract,
                "updates_recorded": len(sample_trace), "updates": sample_trace,
            }, replace=True)
            return file_hash(trace_path)

        def committed_checkpoint_path():
            latest_path = run / "LATEST.json"
            if not latest_path.is_file():
                return None
            latest = read_json(latest_path)
            checkpoint_path = inside(run / latest["path"])
            receipt_path, state_path = checkpoint_path / "checkpoint.json", checkpoint_path / "state.pt"
            if latest.get("step") != step or not receipt_path.is_file() or not state_path.is_file():
                return None
            receipt = read_json(receipt_path)
            if receipt.get("step") != step or receipt.get("identity") != key:
                return None
            return checkpoint_path

        def terminalize(status, *, reason, checkpoint_path=None, model_digest=None,
                        parameters_changed=None, preserve_existing_trace=False):
            active_seconds = session.freeze()
            if active_seconds > spec.max_seconds:
                status = "BUDGET_OVERRUN"
            budget_compliant = active_seconds <= spec.max_seconds
            checkpoint_path = checkpoint_path or committed_checkpoint_path()
            checkpoint_committed = checkpoint_path is not None
            updates_complete = step == spec.updates
            validation_complete = final_validation is not None and math.isfinite(final_validation)
            complete = (status == "COMPLETE" and updates_complete and checkpoint_committed
                        and budget_compliant and validation_complete)
            if not complete and status == "COMPLETE":
                status = "BUDGET_EXHAUSTED"
            if preserve_existing_trace and (run / "SAMPLING_TRACE.json").is_file():
                trace_hash = file_hash(run / "SAMPLING_TRACE.json")
            else:
                trace_hash = persist_sampling_trace("complete" if complete else "partial")
            budget_at_report = session.snapshot(status=status)
            stage_at_report = budget_at_report["stage_seconds"]
            report = {
                "run": str(run), "steps": step, "planned": spec.updates,
                "complete": complete, "updates_complete": updates_complete,
                "checkpoint_committed": checkpoint_committed,
                "budget_compliant": budget_compliant,
                "validation_complete": validation_complete,
                "status": status, "budget_status": status,
                "budget_contract_version": BUDGET_CONTRACT_VERSION,
                "budget_contract": contract,
                "budget_events": [dict(item) for item in budget_events],
                "active_total_seconds": active_seconds,
                "accounted_active_stage_seconds": budget_at_report["accounted_active_stage_seconds"],
                "unattributed_active_seconds": budget_at_report["unattributed_active_seconds"],
                "wall_seconds": max(0.0, wall_clock() - run_started_epoch),
                "overrun_seconds": max(0.0, active_seconds - spec.max_seconds),
                "purpose": spec.purpose, "seconds": active_seconds,
                "initial_validation_l1": initial_validation,
                "final_validation_l1": final_validation,
                "validation_history": validation_history,
                "final_validation_skip_reason": None if validation_complete else reason,
                "parameters_changed": parameters_changed,
                "model_digest": model_digest,
                "checkpoint": str(checkpoint_path) if checkpoint_path else None,
                "sampling_mode": spec.sampling_mode,
                "sampling_contract_sha256": digest(sampling_contract),
                "sampling_contract": sampling_contract,
                "training_subset_manifest_sha256": subset_manifest_hash,
                "training_dose_manifest_sha256": dose_manifest_hash,
                "sampling_trace": str(run / "SAMPLING_TRACE.json"),
                "sampling_trace_sha256": trace_hash,
                "closed_loop_learning": "not assessed by training loss",
                "resource_scope": spec.resource_scope,
                "paused": status == "PAUSED",
                "stage_seconds_at_active_cutoff": stage_at_report,
                "stage_timing_scope": "host-observed aggregates; CUDA kernel time is not separately measured",
                "terminal_artifact_flush_in_active_total": False,
            }
            flush_started = monotonic_clock()
            write_json(run / "TRAINING_REPORT.json", report, replace=True)
            flush_duration = monotonic_clock() - flush_started
            if math.isfinite(flush_duration) and flush_duration >= 0:
                session.record_stage("terminal_artifact_flush_outside_active_cutoff", flush_duration)
            ledger_row = write_ledger(status)
            report["wall_seconds"] = ledger_row["wall_seconds"]
            write_json(run / "TRAINING_REPORT.json", report, replace=True)
            progress(
                run, "train", status, step, spec.updates,
                elapsed=active_seconds, budget=spec.max_seconds,
                active_total_seconds=active_seconds, wall_seconds=ledger_row["wall_seconds"],
                budget_contract_version=BUDGET_CONTRACT_VERSION, budget_status=status,
                budget_compliant=budget_compliant,
                validation_l1=final_validation, checkpoint=str(checkpoint_path) if checkpoint_path else None,
                checkpoint_committed=checkpoint_committed, overrun_seconds=report["overrun_seconds"],
                stage_seconds=ledger_row["stage_seconds"], loss=losses[-1]["loss"] if losses else None)
            return report

        def checkpoint():
            state_started = monotonic_clock()
            remaining_at_entry = session.remaining()
            if remaining_at_entry <= 0:
                budget_events.append({"type": "MANDATORY_CHECKPOINT_AFTER_DEADLINE", "step": step,
                                      "active_seconds": session.elapsed()})
            elif remaining_at_entry <= session.finalization_reserve:
                budget_events.append({"type": "MANDATORY_CHECKPOINT_BELOW_RESERVE", "step": step,
                                      "active_seconds": session.elapsed()})
            state = {
                "identity": key, "step": step, "elapsed": session.elapsed(),
                "budget_contract_version": BUDGET_CONTRACT_VERSION,
                "budget_contract": contract,
                "budget_events": [dict(item) for item in budget_events],
                "budget_snapshot": session.snapshot(status="RUNNING"),
                "model": policy.state_dict(), "optimizer": optimizer.state_dict(),
                "sampler": rng.bit_generator.state, "rng": rng_state(),
                "losses": losses, "sample_trace": sample_trace,
                "sampling_contract": sampling_contract,
                "stats": bundle["stats"], "train_spec": asdict(spec),
                "task_spec": bundle["task_contract"]["spec"], "initial_digest": initial_digest,
                "initial_validation": initial_validation, "dataset": str(dataset),
                "validation_history": validation_history,
            }
            path = run / "checkpoints" / f"step_{step:06d}"
            if not path.exists():
                pending = run / "checkpoints" / f".pending_{step:06d}"
                pending.mkdir(parents=True, exist_ok=False)
                buffer = io.BytesIO()
                torch.save(state, buffer)
                atomic_write(pending / "state.pt", buffer.getvalue())
                write_json(pending / "checkpoint.json", {
                    "identity": key, "step": step, "sha256": file_hash(pending / "state.pt")})
                pending.rename(path)
            session.record_stage("checkpoint_state_serialization_and_commit",
                                 monotonic_clock() - state_started)
            trace_started = monotonic_clock()
            write_json(run / "LATEST.json", {"path": path.relative_to(run).as_posix(), "step": step}, replace=True)
            persist_sampling_trace("running")
            session.record_stage("trace_and_pointer_persistence", monotonic_clock() - trace_started)
            progress_status = "BUDGET_OVERRUN" if session.elapsed() > spec.max_seconds else "RUNNING"
            telemetry_started = monotonic_clock()
            publish(progress_status, progress_status, step, checkpoint=str(path),
                    checkpoint_committed=True, loss=losses[-1]["loss"] if losses else None)
            session.record_stage("telemetry_persistence", monotonic_clock() - telemetry_started)
            return path

        try:
            if resume and not session.can_initialize():
                latest = read_json(run / "LATEST.json") if (run / "LATEST.json").exists() else None
                step = latest.get("step", 0) if latest else 0
                checkpoint_path = inside(run / latest["path"]) if latest else None
                publish("BUDGET_EXHAUSTED", "BUDGET_EXHAUSTED", step,
                        checkpoint_committed=checkpoint_path is not None,
                        budget_admission="initialization_refused")
                return terminalize("BUDGET_EXHAUSTED", reason="initialization reserve unavailable",
                                   checkpoint_path=checkpoint_path, preserve_existing_trace=True)
            if should_stop(run, scope=spec.resource_scope):
                if resume and (run / "LATEST.json").exists():
                    latest = read_json(run / "LATEST.json")
                    step = latest["step"]
                    checkpoint_path = inside(run / latest["path"])
                else:
                    checkpoint_path = None
                publish("PAUSED", "PAUSED", step, checkpoint_committed=checkpoint_path is not None)
                return terminalize("PAUSED", reason="user pause before model initialization",
                                   checkpoint_path=checkpoint_path, preserve_existing_trace=resume)
            publish("RUNNING", "LOADING", 0, checkpoint_committed=False)
            if not session.can_initialize():
                publish("BUDGET_EXHAUSTED", "BUDGET_EXHAUSTED", 0,
                        checkpoint_committed=False, budget_admission="initialization_refused")
                return terminalize("BUDGET_EXHAUSTED", reason="initialization reserve unavailable")

            seed_all(spec.seed)
            with session.measure("model_initialization_and_optimizer_setup"):
                policy = model(spec, bundle["task_contract"]["spec"]["image_size"])
                optimizer = torch.optim.AdamW(policy.parameters(), lr=spec.learning_rate, weight_decay=1e-4)
                rng = np.random.default_rng(sampler_seed)
                initial_digest = tensor_digest(policy)

            if resume:
                with session.measure("checkpoint_restore_cpu_and_state_apply"):
                    restored = newest_committed_checkpoint(run, key)
                if restored:
                    _, state = restored
                    if state["identity"] != key:
                        raise ValueError("Checkpoint belongs to another run")
                    if state.get("budget_contract_version") != BUDGET_CONTRACT_VERSION or state.get("budget_contract") != contract:
                        raise ValueError("Checkpoint budget contract is missing or drifted")
                    if state.get("train_spec") != asdict(spec):
                        raise ValueError("Checkpoint TrainSpec drift")
                    session.raise_elapsed_floor(state["elapsed"])
                    policy.load_state_dict(state["model"])
                    optimizer.load_state_dict(state["optimizer"])
                    step, losses = state["step"], state["losses"]
                    if state.get("sampling_contract") != sampling_contract:
                        raise ValueError("Checkpoint sampling contract drift")
                    sample_trace = state.get("sample_trace", [])
                    if len(sample_trace) != state["step"]:
                        raise ValueError("Checkpoint sample trace update sequence is incomplete")
                    if [row.get("update") for row in sample_trace] != list(range(1, state["step"] + 1)):
                        raise ValueError("Checkpoint sample trace update sequence is incomplete")
                    rng.bit_generator.state = state["sampler"]
                    restore_rng(state["rng"])
                    initial_digest = state["initial_digest"]
                    initial_validation = state["initial_validation"]
                    validation_history = list(state.get("validation_history", []))
                elif (run / "LATEST.json").exists():
                    raise ValueError("Resume run has a latest pointer but no committed checkpoint")

            if session.elapsed() >= spec.max_seconds:
                dest = committed_checkpoint_path()
                return terminalize(
                    "BUDGET_OVERRUN" if session.elapsed() > spec.max_seconds else "BUDGET_EXHAUSTED",
                    reason="budget spent during model setup or checkpoint restore", checkpoint_path=dest,
                    preserve_existing_trace=dest is None)

            if initial_validation is None and session.can_start_validation() and not should_stop(run, scope=spec.resource_scope):
                with session.measure("initial_validation"):
                    initial_validation = validation(policy, valid_data, spec.device)
                validation_history.append({"step": 0, "l1": initial_validation})
            if initial_validation is None:
                final_validation_skip_reason = "initial validation reserve unavailable or pause requested"

            def update_checkpoint_if_needed():
                latest = read_json(run / "LATEST.json") if (run / "LATEST.json").exists() else None
                if latest and latest.get("step") == step:
                    return inside(run / latest["path"])
                return checkpoint()

            if not resume:
                checkpoint()
            elif restored is None and not (run / "LATEST.json").exists():
                checkpoint()

            if initial_validation is None:
                if should_stop(run, scope=spec.resource_scope):
                    status = "PAUSED"
                    reason = "user pause before initial validation"
                else:
                    status = "BUDGET_OVERRUN" if session.elapsed() > spec.max_seconds else "BUDGET_EXHAUSTED"
                    reason = final_validation_skip_reason
                dest = committed_checkpoint_path()
                return terminalize(status, reason=reason, checkpoint_path=dest,
                                   preserve_existing_trace=resume and dest is None)

            policy.train()
            while step < spec.updates and not should_stop(run, scope=spec.resource_scope):
                if not session.can_start_update():
                    break
                with session.measure("sample_selection"):
                    indices, selected = train_data.sample(
                        rng, spec.batch_size, sampling_contract=sampling_contract, return_trace=True)
                with session.measure("batch_materialization"):
                    batch = train_data.batch(indices, spec.device)
                with session.measure("forward_backward_optimizer_host_observed"):
                    optimizer.zero_grad(set_to_none=True)
                    loss, details = policy(batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite ACT loss")
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10., error_if_nonfinite=True)
                    optimizer.step()
                    step += 1
                    sample_trace.append({"update": step, "samples": selected})
                    losses.append({"step": step, "loss": float(loss.detach()), "grad_norm": float(norm),
                                   "sample_digest": digest(indices)})
                if step % 10 == 0:
                    publish("RUNNING", "RUNNING", step, loss=losses[-1]["loss"],
                            grad_norm=losses[-1]["grad_norm"],
                            checkpoint_committed=committed_checkpoint_path() is not None)
                if step % spec.checkpoint_every == 0:
                    with session.measure("periodic_validation"):
                        validation_history.append({"step": step, "l1": validation(policy, valid_data, spec.device)})
                    checkpoint()
                    print(f"ACT update {step}/{spec.updates}: loss={losses[-1]['loss']:.6f}", flush=True)
                if pause_after is not None and step == pause_after:
                    write_json(stop_path(run), {"reason": "training recovery probe"})

            paused = should_stop(run, scope=spec.resource_scope)
            updates_complete = step == spec.updates
            dest = update_checkpoint_if_needed()
            with session.measure("final_model_digest"):
                current_digest = tensor_digest(policy)
            parameters_changed = current_digest != initial_digest
            if paused:
                status, final_validation_skip_reason = "PAUSED", "user pause exit"
            elif not updates_complete:
                status, final_validation_skip_reason = "BUDGET_EXHAUSTED", "update admission reserve reached"
            elif session.elapsed() > spec.max_seconds:
                status, final_validation_skip_reason = "BUDGET_OVERRUN", "budget overrun before final validation"
            elif session.can_start_validation():
                with session.measure("final_validation"):
                    final_validation = validation(policy, valid_data, spec.device)
                if not validation_history or validation_history[-1]["step"] != step:
                    validation_history.append({"step": step, "l1": final_validation})
                status, final_validation_skip_reason = "COMPLETE", None
            else:
                status, final_validation_skip_reason = "BUDGET_EXHAUSTED", "final validation reserve unavailable"

            if session.elapsed() > spec.max_seconds:
                status = "BUDGET_OVERRUN"
            return terminalize(status, reason=final_validation_skip_reason, checkpoint_path=dest,
                               model_digest=current_digest, parameters_changed=parameters_changed)
        except Exception as exc:
            session.freeze()
            try:
                persist_sampling_trace("failed")
                publish("FAILED", "FAILED", step, error=str(exc),
                        checkpoint_committed=committed_checkpoint_path() is not None)
                write_json(run / "FAILURE.json", {
                    "type": type(exc).__name__, "message": str(exc), "step": step,
                    "budget_contract_version": BUDGET_CONTRACT_VERSION,
                    "active_total_seconds": session.elapsed(),
                }, replace=True)
            except Exception:
                pass
            raise
