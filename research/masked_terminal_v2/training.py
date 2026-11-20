from pathlib import Path
import random
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.f4_learning.dense_cache import load_pool
from research.late_supervision.training import state_digest, Samplers
from research.p1_closeout.runtime import Budget, Paused, progress


def _masked_smooth_l1(prediction, target, mask, beta):
    import torch
    per_coordinate = torch.nn.functional.smooth_l1_loss(
        prediction, target, beta=beta, reduction="none")
    weighted = per_coordinate * mask
    valid = mask.sum(dim=(-2, -1))
    if torch.any(valid <= 0):
        raise ValueError("masked context has no valid coordinates")
    # Normalize each context by its legal coordinates, then average contexts.
    return (weighted.sum(dim=(-2, -1)) / valid).mean()


def train(cfg, run, seed, arm="candidate", *, device="cuda", pause_after=None):
    import torch
    run = Path(run)
    budget = Budget(run, cfg["caps_hours"]["train_each"])
    budget.tick()
    base.seed_all(seed, torch)
    dense = load_pool(cfg["dense_cache"], "train")
    features = run.parent.parent / "features/FEATURES.npz"
    receipt = common.read_json(features.parent / "RESULT.json")
    if common.sha256_file(features) != receipt["feature_sha256"]:
        raise ValueError("repair feature cache drift")
    with np.load(features, allow_pickle=False) as d:
        late = {k: d[k] for k in d.files}
    z = torch.as_tensor(dense["z"], device=device)
    y = torch.as_tensor(dense["labels"], device=device)
    late_z = torch.as_tensor(late["z"], device=device)
    late_y = torch.as_tensor(late["labels"], device=device)
    late_m = torch.as_tensor(late["masks"], device=device)
    head = bridge.build_head(z.shape[-1], {"head": cfg["head"]}).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    if arm == "control":
        source, _ = base.load_checkpoint(cfg["controls"][f"control_{seed}"]["run"])
    elif arm == "candidate":
        source, _ = base.load_checkpoint(cfg["initial"][str(seed)]["run"])
    else:
        raise ValueError(f"unknown repair arm: {arm}")
    head.load_state_dict(source["head"])
    opt.load_state_dict(source["optimizer"])
    random.setstate(source["python_rng"])
    np.random.set_state(source["numpy_rng"])
    torch.set_rng_state(source["torch_rng"])
    rng = Samplers(seed, cfg["train"]["late_rng_offset"])
    identity = f"{cfg['digest']}|{arm}|{seed}"
    step = 0
    if (run / "CHECKPOINT.json").exists():
        saved, _ = base.load_checkpoint(run)
        step = base.restore(saved, head, opt, rng, identity, torch)
    try:
        while step < cfg["train"]["updates"]:
            budget.tick()
            idx = rng.original.integers(len(z), size=cfg["train"]["batch"])
            batch_z = z[idx].reshape(-1, z.shape[-1]).clone()
            batch_y = y[idx].reshape(-1, 6, 2).clone()
            batch_m = torch.ones_like(batch_y)
            late_idx = rng.late.integers(len(late_z), size=cfg["train"]["candidate_late_contexts"])
            n = len(late_idx)
            if arm == "candidate":
                batch_z[-n:] = late_z[late_idx]
                batch_y[-n:] = late_y[late_idx]
                batch_m[-n:] = late_m[late_idx]
            opt.zero_grad(set_to_none=True)
            prediction = head(batch_z)
            loss = _masked_smooth_l1(prediction, batch_y, batch_m, cfg["train"]["beta"])
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite masked SmoothL1")
            loss.backward()
            opt.step()
            step += 1
            if step % cfg["train"]["checkpoint_every"] == 0 or step == cfg["train"]["updates"]:
                base.save_checkpoint(run, head, opt, step, rng, identity, budget)
            if step % 25 == 0 or step == cfg["train"]["updates"]:
                progress(run, "N20 repair masked SmoothL1", updates=step,
                         updates_planned=cfg["train"]["updates"], seed=seed,
                         arm=arm, loss=float(loss.item()))
            budget.tick()
            if pause_after is not None and step == pause_after:
                raise Paused("isolated repair pause")
    except Paused:
        base.save_checkpoint(run, head, opt, step, rng, identity, budget)
        raise
    _, pointer = base.load_checkpoint(run)
    result = {"status": "COMPLETE", "contract_digest": cfg["digest"],
              "identity": identity, "seed": seed, "arm": arm, "updates": step,
              "endpoint_sha256": pointer["sha256"], "mask_valid_lanes": 6 if arm == "control" else 5,
              "source_head_sha256": state_digest(source["head"]),
              "optimizer_source_sha256": state_digest(source["optimizer"]),
              "loss": float(loss.item())}
    common.write_json(run / "RESULT.json", result)
    return result
