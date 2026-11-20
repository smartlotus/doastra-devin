# Local port of the read-only historical Alpha trainer.
# Only separately authorized bounded smoke (1..10 updates); NOT launched by repair.
# Resume/full training and exact data-cursor recovery remain unqualified.
# Native architecture with strict full-base initialization and corrected task loss.
"""Phase Alpha stage-C: SmolVLA 40000-step clean fine-tuning for PushT.

Derived from the 2026-08-28 smoke trainer (300 steps, VRAM 2.8GB @bs4, inference
path OK) plus the full-state checkpoint protocol from
multi_policy/vqbet/train_protocol.py.

Numerics: plan §3.4 requires bf16 autocast WITHOUT GradScaler. That smoke did not
actually prove it -- torch.amp.autocast("cuda") defaults to float16, so the smoke
ran scaler-less fp16. AUTOCAST_DTYPE is now explicit bf16 and the stage-C preflight
re-smokes this path before the 40k.

Resume: --resume <checkpoint_dir> with train_state.pt (full state). No
weights-only resume. Atomic checkpoint publish. Heartbeat for the panel.
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from research.smolvla_repair_20261018 import core as repair
repair.offline_environment()
WORKSPACE = repair.ROOT
SOURCE = repair.SOURCE
sys.path.insert(0, str(SOURCE / "work" / "pushT-so100" / "multi_policy" / "vqbet"))


from train_protocol import (  # noqa: E402
    acquire_controller_lock,
    atomic_checkpoint_dir,
    canonical_json,
    load_training_state,
    save_training_state,
    write_run_manifest,
    write_terminal_lock,
)

OUT_ROOT = WORKSPACE / "runs" / "smolvla_pretrained_adaptation"
BASE_MODEL = "lerobot/smolvla_base"
FALLBACK_TASK = "push the T-shaped block to the target position"
IMAGE_KEYS = ["observation.images.cam_top", "observation.images.cam_side"]
POLICY_KWARGS = dict(n_obs_steps=1, chunk_size=16, n_action_steps=6)
# torch.amp.autocast("cuda") defaults to float16; scaler-less fp16 underflows to zero
# gradients. Plan §3.4 mandates bf16, so the dtype is stated, not inherited.
AUTOCAST_DTYPE = torch.bfloat16


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", default=str(repair.DATA))
    p.add_argument("--output-dir", default=str(OUT_ROOT))
    p.add_argument("--run-id", required=True)
    p.add_argument("--contract", required=True)
    p.add_argument("--training-steps", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--log-freq", type=int, default=100)
    p.add_argument("--save-freq", type=int, default=2000)
    p.add_argument("--heartbeat-seconds", type=int, default=60)
    p.add_argument("--grad-clip-norm", type=float, default=10.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None)
    # Plan §3.6 smoke: exercise the real training path without publishing ~1GB of weights.
    p.add_argument("--no-checkpoint", action="store_true")
    return p.parse_args()


def retire_stale(dst: Path) -> None:
    """Move an existing checkpoint aside instead of failing the publish.

    A retry must never destroy the checkpoint it resumed from, so the old
    directory is renamed, not deleted.
    """

    if dst.exists():
        dst.rename(dst.with_name(f"{dst.name}.superseded-{time.strftime('%Y%m%d_%H%M%S')}"))


def append_metric(run_dir, record):
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def save_checkpoint(run_dir, name, policy, pre, post, opt, sched, step, run_id, digest, updates, skips):
    dst = run_dir / "checkpoints" / name
    retire_stale(dst)
    with atomic_checkpoint_dir(dst) as tmp:
        policy.save_pretrained(tmp)
        pre.save_pretrained(tmp)
        post.save_pretrained(tmp)
        save_training_state(tmp, policy, opt, sched, None, step=step,
                            metadata={"run_id": run_id, "config_digest": digest,
                                      "optimizer_updates": updates, "skips": skips,
                                      "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    dst.joinpath("checkpoint_manifest.json").write_text(
        json.dumps({"name": name, "step": step, "run_id": run_id, "config_digest": digest,
                    "optimizer_updates": updates, "skips": skips}, indent=1), encoding="utf-8")
    return dst


def publish_atomic(tmp, target, attempts=5, delay=0.05):
    # Windows raises PermissionError on replace while any reader/scanner holds the target open.
    for attempt in range(attempts):
        try:
            tmp.replace(target)
            return True
        except PermissionError:
            if attempt + 1 < attempts:
                time.sleep(delay)
        except OSError as error:
            print(f"[heartbeat] publish failed for {target.name}: {error}", flush=True)
            return False
    print(f"[heartbeat] publish skipped, {target.name} busy after {attempts} tries", flush=True)
    return False


def write_heartbeat(run_dir, step, phase, metrics):
    tmp = run_dir / ".hb.tmp"
    tmp.write_text(json.dumps({"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "run_id": run_dir.name, "step": step,
                               "phase": phase, "metrics": metrics}, indent=1), encoding="utf-8")
    publish_atomic(tmp, run_dir / "heartbeat.json")


def validate_batch_shapes(batch, cfg):
    """Plan §3.6 shape contract, asserted once on the real preprocessed batch.

    Only structural invariants are checked: the policy legitimately resizes and pads
    images and pads the action/state width, so exact sizes are reported, not demanded.
    """
    report, bsz = {}, None
    for key, val in batch.items():
        if not torch.is_tensor(val):
            continue
        if bsz is None:
            bsz = val.shape[0]
        elif val.shape[0] != bsz:
            raise ValueError(f"batch size mismatch: {key} has {val.shape[0]}, expected {bsz}")
        report[key] = list(val.shape)
    for key in IMAGE_KEYS:
        shape = report.get(key)
        if shape is None or len(shape) != 4 or shape[1] != 3 or shape[2] != shape[3]:
            raise ValueError(f"camera {key} is not 4-D square RGB, got {shape}")
    for key, shape in report.items():
        if key.startswith("observation.") and not shape:
            raise ValueError(f"empty tensor for {key}")
    act_key = next((k for k, f in (cfg.output_features or {}).items()), None)
    act_shape = report.get(act_key) if act_key else None
    if act_shape is None or len(act_shape) != 3:
        raise ValueError(f"action {act_key} is not (batch, chunk, dim), got {act_shape}")
    if act_shape[1] not in (cfg.chunk_size, cfg.n_action_steps):
        raise ValueError(f"action chunk axis {act_shape[1]} is neither chunk_size={cfg.chunk_size} "
                         f"nor n_action_steps={cfg.n_action_steps}")
    if act_shape[2] < 2:
        raise ValueError(f"PushT needs a 2-D action width, got {act_shape[2]}")
    return bsz, report


def config_fingerprint(cfg) -> str:
    """Cross-process-stable run identity: config plus its numerics setting.

    The AMP dtype belongs in the digest because switching bf16 <-> fp16 changes the
    loss landscape, so a resume under a different numerics setting must be rejected.
    pretrained_path is excluded on purpose: --resume assigns it, and every retry has
    to reproduce the digest already recorded in run_manifest.json.
    """
    snapshot = {k: v for k, v in cfg.__dict__.items() if k != "pretrained_path"}
    payload = canonical_json(snapshot) + f"|amp={AUTOCAST_DTYPE},grad_scaler=none"
    return "smolvla-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def main():
    args = parse_args()
    contract = repair.validate_training_contract(args)
    deadline = time.monotonic() + contract["seconds_limit"]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    gen = torch.Generator(); gen.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise SystemExit("[fatal] bf16 autocast is required (plan §3.4) but this GPU reports no bf16 support")
    run_dir = repair.local_output(Path(args.output_dir) / args.run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    from lerobot.configs.types import FeatureType
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    ds_meta = repair.metadata()
    features = dataset_to_policy_features(ds_meta.features)
    for k in IMAGE_KEYS:
        if k in features:
            features[k].shape = (3, 224, 224)
    out_f = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    in_f = {k: f for k, f in features.items() if k not in out_f}

    cfg = repair.repaired_config(str(device))
    obs_idx = cfg.observation_delta_indices or [0]
    act_idx = cfg.action_delta_indices or [0]
    delta_ts = {**{k: [i / ds_meta.fps for i in obs_idx] for k in in_f},
                **{k: [i / ds_meta.fps for i in act_idx] for k in out_f}}
    dataset = LeRobotDataset("local/so100-pusht", root=repair.DATA, delta_timestamps=delta_ts, video_backend="pyav")

    manifest = {"run_id": args.run_id, "mode": "full_pretrained_pusht_adaptation_bounded_smoke",
                "config": {**POLICY_KWARGS, "training_steps": args.training_steps, "batch_size": args.batch_size,
                           "lr": args.lr, "lr_schedule": "cosine-after-warmup", "weight_decay": 1e-10,
                           "pretrained_base": BASE_MODEL, "task": FALLBACK_TASK,
                           "optimizer": "Adam(no-scaler,bf16-autocast)",
                           "amp_dtype": str(AUTOCAST_DTYPE), "grad_scaler": None,
                           "pretrained_path": str(repair.BASE),
                           "base_revision": repair.BASE_REVISION,
                           "task_loss": "real_xy_dimensions_and_action_is_pad",
                           "action_delta_indices": [int(i) for i in act_idx],
                           "observation_delta_indices": [int(i) for i in obs_idx]},
                "data": {"dataset": str(Path(args.data_path).absolute()),
                         "total_episodes": int(ds_meta.total_episodes),
                         "total_frames": int(ds_meta.total_frames), "fps": ds_meta.fps,
                         "image_keys": IMAGE_KEYS},
                "resume_source": str(Path(args.resume).resolve()) if args.resume else None,
                "config_digest": config_fingerprint(cfg),
                "protocol": "phase-alpha"}
    # write_run_manifest rejects a non-empty dir without a manifest, and
    # acquire_controller_lock writes controller.lock into run_dir — so the
    # manifest must land first (same order as multi_policy/vqbet/train_clean.py).
    write_run_manifest(run_dir, manifest)
    acquire_controller_lock(run_dir, args.run_id)
    config_digest = manifest["config_digest"]

    step = 0
    if args.resume:
        ck = Path(args.resume)
        if not (ck / "train_state.pt").exists():
            raise SystemExit(f"[fatal] resume requires full train_state.pt: {ck}")
        cfg.pretrained_path = str(ck.absolute())

    policy, loading_report = repair.load_pretrained(str(device))
    (run_dir / "PRETRAIN_LOAD.json").write_text(json.dumps(loading_report, indent=2), encoding="utf8")
    policy.to(device); policy.train()
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[smolvla] params={sum(p.numel() for p in policy.parameters())/1e6:.0f}M trainable={trainable/1e6:.0f}M", flush=True)

    pre, post = make_pre_post_processors(cfg, dataset_stats=ds_meta.stats)
    optimizer = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-10)

    def lr_lambda(s):
        if s < args.warmup_steps:
            return s / max(1, args.warmup_steps)
        prog = (s - args.warmup_steps) / max(1, args.training_steps - args.warmup_steps)
        return max(0.05, 0.5 * (1 + math.cos(math.pi * prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if args.resume:
        st = load_training_state(Path(args.resume), policy, optimizer, sched, None)
        step = st["step"]
        n_updates = int((st.get("metadata") or {}).get("optimizer_updates") or 0)
        print(f"[smolvla] resumed at step {step} with optimizer_updates={n_updates}", flush=True)
    else:
        n_updates = 0

    # A resume must not try to re-publish the checkpoint it just loaded.
    next_save = (step // args.save_freq + 1) * args.save_freq
    n_skips = 0
    n_bad_grads = 0
    shapes_checked = False
    shape_report = None
    autocast_dtype = AUTOCAST_DTYPE if device.type == "cuda" else None
    loader = torch.utils.data.DataLoader(dataset, num_workers=0, batch_size=args.batch_size,
                                         shuffle=True, pin_memory=(device.type == "cuda"),
                                         generator=gen, drop_last=True)
    print(f"[smolvla] Training started. steps={args.training_steps} batch={args.batch_size} device={device} "
          f"autocast={autocast_dtype} next_save={next_save}", flush=True)

    hb_last = 0.0
    status = "failed"
    try:
        done = step >= args.training_steps
        while not done:
            for batch in loader:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Frozen smoke wall budget exhausted")
                if (repair.ROOT / "STOP").exists():
                    raise RuntimeError("User STOP: no next update")
                batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                if "task" not in batch:
                    bsz = next(v.shape[0] for v in batch.values() if torch.is_tensor(v))
                    batch["task"] = [FALLBACK_TASK] * bsz
                batch = pre(repair.canonical_batch(batch))
                if not shapes_checked:
                    shapes_checked = True
                    observed_bsz, shape_report = validate_batch_shapes(batch, cfg)
                    print("[smolvla] shape contract OK: batch="
                          f"{observed_bsz} " + " ".join(f"{k}={tuple(v)}" for k, v in shape_report.items()),
                          flush=True)
                with torch.amp.autocast(device_type=device.type, dtype=AUTOCAST_DTYPE,
                                         enabled=(device.type == "cuda")):
                    loss, _ = policy.forward(batch)
                lf = float(loss.item())
                save_due = (not args.no_checkpoint) and step >= next_save
                if not math.isfinite(lf):
                    n_skips += 1
                    gnorm = float("nan")
                    print(f"[warn] non-finite loss at step {step}; skipped", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                else:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(
                        [p for p in policy.parameters() if p.requires_grad], args.grad_clip_norm))
                    optimizer.step()
                    sched.step()
                    n_updates += 1
                    if not math.isfinite(gnorm) or gnorm == 0.0:
                        n_bad_grads += 1
                        print(f"[warn] step={step} grad_norm={gnorm} "
                              "(zero/NaN gradient -> numerics or data problem)", flush=True)
                if step % args.log_freq == 0:
                    vram = torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else 0
                    print(f"[smolvla] step={step} phase=fine-tune loss={lf:.6f} updates={n_updates} "
                          f"skips={n_skips} bad_grads={n_bad_grads} grad_norm={gnorm:.4g} "
                          f"lr={sched.get_last_lr()[0]:.8f} vram={vram}MB", flush=True)
                    append_metric(run_dir, {"step": step, "loss": lf, "grad_norm": gnorm,
                                            "updates": n_updates, "skips": n_skips,
                                            "bad_grads": n_bad_grads,
                                            "lr": sched.get_last_lr()[0],
                                            "vram_mb": int(vram), "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
                now = time.time()
                if now - hb_last >= args.heartbeat_seconds:
                    write_heartbeat(run_dir, step, {"name": "fine-tune", "autocast": str(autocast_dtype)},
                                    {"loss": lf if math.isfinite(lf) else None,
                                     "grad_norm": gnorm, "updates": n_updates, "skips": n_skips,
                                     "bad_grads": n_bad_grads,
                                     "lr": sched.get_last_lr()[0]})
                    hb_last = now
                if save_due:
                    save_checkpoint(run_dir, f"step_{step}", policy, pre, post, optimizer, sched, step,
                                    args.run_id, config_digest, n_updates, n_skips)
                    print(f"[checkpoint] saved step={step} updates={n_updates}", flush=True)
                    next_save += args.save_freq
                step += 1
                if step >= args.training_steps:
                    done = True
                    break
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as e:
        status = "failed"
        print(f"[failure] {e!r}", flush=True)
        import traceback; traceback.print_exc()
    finally:
        final_error = None
        final_dir = None
        if args.no_checkpoint:
            final_error = "skipped: --no-checkpoint (preflight smoke)"
        elif status == "completed":
            # final_model only for a clean finish: an interrupted/failed run must not
            # publish a broken "final_model" that an unguarded consumer could auto-load
            # (infer.py picks the newest final_model; eval fingerprints require step 40000).
            try:
                final_dir = save_checkpoint(run_dir, "final_model", policy, pre, post, optimizer, sched,
                                            step, args.run_id, config_digest, n_updates, n_skips)
            except Exception as exc:  # noqa: BLE001 - the terminal record must still be written
                final_error = repr(exc)
                print(f"[warn] final checkpoint publish failed: {final_error}", flush=True)
        else:
            final_error = f"skipped: status={status}"
        write_heartbeat(run_dir, step, {"name": "fine-tune"},
                        {"loss": None, "updates": n_updates, "skips": n_skips,
                         "bad_grads": n_bad_grads,
                         "status": status, "final_checkpoint": str(final_dir)})
        (run_dir / "terminal.json").write_text(json.dumps(
            {"run_id": args.run_id, "status": status, "step": step, "updates": n_updates,
             "skips": n_skips, "bad_grads": n_bad_grads,
             "amp_dtype": str(autocast_dtype), "shapes": shape_report,
             "final_checkpoint": str(final_dir),
             "final_checkpoint_error": final_error, "config_digest": config_digest,
             "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1), encoding="utf-8")
        print(f"[done] status={status} step={step} updates={n_updates} skips={n_skips} "
              f"bad_grads={n_bad_grads}", flush=True)
        if status == "completed" and final_dir is not None:
            # terminal.lock stops a finished run being restarted over itself; a failure
            # must stay retryable, so no lock then.
            try:
                write_terminal_lock(run_dir, args.run_id, status, step, config_digest)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] could not write terminal.lock: {exc}", flush=True)


if __name__ == "__main__":
    main()
