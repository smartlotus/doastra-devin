"""Formal direction-one development pilot: four readout-package cells x two heads.

This runner consumes the measured frozen feature cache. It is a development
experiment, not an independent confirmation or a final method claim.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
PLAN = ROOT / "plans/20261017_readout_pilot_preparation"
CACHE = ROOT / "reports/readout_full_cost_20261017"
RUN = ROOT / "runs/readout_formal_pilot_20261017"
ART = ROOT / "data/standalone_fte_20261017"
RESET_POOL = ROOT / "runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def digest_state(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_readout(kind):
    from research.readout_full_cost_20261017 import make_readout as build
    return build(kind)


def build_head():
    from research.skill_recovery import teacher_feature_bridge as bridge
    return bridge.build_head(266, {"head": {"hidden": 256}})


def contract():
    c = read(PLAN / "FORMAL_PILOT_CONTRACT_DRAFT.json")
    c["cells_origins"] = ["task", "random42001"]
    c["cells_readouts"] = ["GAP", "spatial"]
    c["execution_enabled"] = True
    c["run_root"] = str(RUN)
    c["cache_root"] = str(CACHE)
    c["cache_sha256"] = sha(CACHE / "FULL_CACHE_RESULT.json")
    c["source_code_sha256"] = sha(Path(__file__))
    c["status"] = "FROZEN_DEVELOPMENT_CONTRACT"
    c["launched_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return c


def prepare():
    if not (CACHE / "FULL_CACHE_RESULT.json").is_file():
        raise FileNotFoundError("full cache result is required")
    c = contract()
    if c["execution_enabled"] is not True:
        raise ValueError("contract must be explicitly enabled by this launch command")
    RUN.mkdir(parents=True, exist_ok=True)
    existing = RUN / "CONTRACT_FROZEN.json"
    if existing.exists():
        old = read(existing)
        if old.get("cache_sha256") != c["cache_sha256"] or old.get("source_code_sha256") != c["source_code_sha256"]:
            raise ValueError("formal contract identity already exists with different inputs")
    else:
        write_json(existing, c)
    plan = np.arange(945, dtype=np.int64)
    rng = np.random.default_rng(806101)
    batches = []
    for _ in range(3000):
        rng.shuffle(plan)
        batches.append(plan[:64].copy())
    batch_path = RUN / "BATCH_PLAN.npy"
    if batch_path.exists():
        if sha(batch_path) != sha(batch_path):
            raise AssertionError("unreachable batch identity check")
    else:
        np.save(batch_path, np.asarray(batches, dtype=np.int64), allow_pickle=False)
    write_json(RUN / "PREPARED.json", {"status": "PREPARED", "contract_sha256": sha(existing), "batch_plan_sha256": sha(batch_path), "cache_sha256": c["cache_sha256"], "models": 8, "updates": 24000})
    print(json.dumps(read(RUN / "PREPARED.json"), ensure_ascii=False))


def guard(c, stage_started, stage_cap, stage_name):
    if time.monotonic() - stage_started > stage_cap:
        raise TimeoutError(f"{stage_name} stage cap {stage_cap}s")
    if (ROOT / "STOP").exists() or (PLAN / "STOP").exists() or (RUN / "STOP").exists():
        raise RuntimeError("STOP requested")
    if shutil.disk_usage(ROOT).free < 1024**3:
        raise RuntimeError("free disk guard")
    output_bytes = sum(path.stat().st_size for path in RUN.rglob("*") if path.is_file())
    if output_bytes > 8 * 1024**3:
        raise RuntimeError("formal output cap 8GiB")


def init_pair(origin, readout_name, seed, device):
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(106101)
        readout = make_readout(readout_name).to(device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = build_head().to(device)
    return readout, head


def save_checkpoint(path, payload):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    torch.load(tmp, map_location="cpu", weights_only=False)
    os.replace(tmp, path)
    return sha(path)


def load_cache(origin):
    train = np.load(CACHE / f"{origin}_train_backbone_cache.npz", mmap_mode="r")
    return train


def train_model(c, origin, readout_name, seed, batch_plan, stage_started):
    import torch
    from research.skill_recovery import teacher_feature_bridge as bridge

    name = f"{origin}_{readout_name}_seed{seed}"
    model_dir = RUN / "models" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    result_path = model_dir / "RESULT.json"
    pointer = model_dir / "CHECKPOINT.json"
    if result_path.exists():
        existing = read(result_path)
        if existing.get("updates") == 3000:
            return existing
    cache = load_cache(origin)
    fmap = cache["maps"]
    states = cache["states"]
    target = bridge.ActionStats(read(ART / "action_stats_6101.json")).normalize(cache["labels"]).astype(np.float32)
    readout, head = init_pair(origin, readout_name, seed, "cuda")
    normal = torch.nn.LayerNorm(64, elementwise_affine=False, eps=1e-5).to("cuda")
    optimizer = torch.optim.AdamW([*readout.parameters(), *head.parameters()], lr=3e-4, weight_decay=0.)
    start_update = 0
    last_loss = None
    if pointer.exists():
        saved = read(pointer)
        payload = torch.load(model_dir / saved["current"], map_location="cpu", weights_only=False)
        if payload["contract_sha256"] != sha(RUN / "CONTRACT_FROZEN.json"):
            raise ValueError(f"contract drift for {name}")
        readout.load_state_dict(payload["readout"]); head.load_state_dict(payload["head"]); optimizer.load_state_dict(payload["optimizer"])
        torch.set_rng_state(payload["torch_rng"].cpu()); torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng"]])
        start_update = payload["update"]; last_loss = payload.get("last_loss")
    init_hash = {"readout": digest_state(readout.state_dict()), "head": digest_state(head.state_dict())} if start_update == 0 else None
    losses = []
    for update in range(start_update, 3000):
        guard(c, stage_started, 4800, "optimization")
        indices = batch_plan[update]
        x = torch.from_numpy(np.asarray(fmap[indices], dtype=np.float32)).to("cuda").reshape(-1, 512, 7, 7)
        state_tensor = torch.from_numpy(np.asarray(states[indices], dtype=np.float32)).to("cuda")
        target_tensor = torch.from_numpy(target[indices]).to("cuda")
        raw = readout(x)
        normalized = normal(raw).reshape(len(indices), 2, 128)
        z = torch.cat([state_tensor, normalized], dim=-1).flatten(1)
        loss = torch.nn.functional.smooth_l1_loss(head(z), target_tensor, beta=.02)
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite loss in {name} update {update + 1}")
        optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([*readout.parameters(), *head.parameters()], 10.); optimizer.step()
        last_loss = float(loss.detach()); losses.append(last_loss)
        completed = update + 1
        if completed % 500 == 0 or completed == 3000:
            checkpoint_name = f"checkpoint_{completed:05d}.pt"
            payload = {"schema": "readout-formal-training-checkpoint-v1", "contract_sha256": sha(RUN / "CONTRACT_FROZEN.json"), "model_name": name, "update": completed, "readout": readout.state_dict(), "head": head.state_dict(), "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(), "sampler": {"update": completed, "batch_plan_sha256": sha(RUN / "BATCH_PLAN.npy")}, "last_loss": losses[-1]}
            cp_sha = save_checkpoint(model_dir / "checkpoints" / checkpoint_name, payload)
            write_json(pointer, {"current": f"checkpoints/{checkpoint_name}", "current_sha256": cp_sha, "update": completed})
            write_json(model_dir / "PROGRESS.json", {"model": name, "update": completed, "last_loss": losses[-1], "checkpoint_sha256": cp_sha})
    endpoint = read(pointer)
    result = {"status": "COMPLETE", "model": name, "origin": origin, "readout": readout_name, "seed": seed, "updates": 3000, "endpoint_checkpoint_sha256": endpoint["current_sha256"], "last_loss": last_loss, "initialization": init_hash, "trainable_parameters": sum(p.numel() for p in [*readout.parameters(), *head.parameters()]), "scientific_scope": "development only; no independent confirmation"}
    write_json(result_path, result)
    del readout, head, optimizer, normal
    torch.cuda.empty_cache()
    return result


class FormalServer:
    def __init__(self, origin, readout_name, seed, model_dir):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.utils import build_inference_frame
        from safetensors.torch import load_file
        from research.skill_recovery import teacher_feature_bridge as bridge

        self.torch = torch; self.bridge = bridge; self.build_frame = build_inference_frame
        self.cfg = PreTrainedConfig.from_pretrained(str(ART)); self.cfg.device = "cuda"
        self.features = read(ART / "features.json"); self.pre, _ = make_pre_post_processors(self.cfg, pretrained_path=str(ART))
        encoder = DiffusionRgbEncoder(self.cfg)
        weights = load_file(str(ART / "encoder.safetensors"))
        if origin == "task":
            encoder.backbone.load_state_dict({key[len("backbone."):]: value for key, value in weights.items() if key.startswith("backbone.")}, strict=True)
        self.backbone = encoder.backbone.eval().to("cuda")
        self.readout = make_readout(readout_name).to("cuda").eval()
        self.head = build_head().to("cuda").eval()
        self.normal = torch.nn.LayerNorm(64, elementwise_affine=False, eps=1e-5).to("cuda").eval()
        checkpoint_pointer = read(Path(model_dir) / "CHECKPOINT.json")
        payload = torch.load(Path(model_dir) / checkpoint_pointer["current"], map_location="cpu", weights_only=False)
        self.readout.load_state_dict(payload["readout"]); self.head.load_state_dict(payload["head"])
        self.stats = bridge.ActionStats(read(ART / "action_stats_6101.json"))

    def chunk(self, window):
        images = []; states = []
        with self.torch.inference_mode():
            for frame in window:
                raw = self.build_frame(observation=frame, ds_features=self.features, device=self.torch.device("cuda"))
                processed = self.pre(raw)
                images.append(self.torch.stack([processed[key] for key in self.cfg.image_features.keys()], dim=1)); states.append(processed["observation.state"])
            image_batch = self.torch.stack(images, dim=1).flatten(0, 2)
            fmap = self.backbone(image_batch)
            normalized = self.normal(self.readout(fmap)).reshape(1, 2, 128)
            state = self.torch.stack(states, dim=1)[0].reshape(1, 2, -1)
            z = self.torch.cat([state, normalized], dim=-1).flatten(1)
            prediction = self.head(z)[0].cpu().numpy()
        return self.stats.unnormalize(prediction).astype("float32")

    def synchronize(self):
        self.torch.cuda.synchronize()

    def close(self):
        del self.backbone, self.readout, self.head, self.normal
        self.torch.cuda.empty_cache()


def evaluate(c, stage_started):
    from spatial.backend import RealBackend
    from research.skill_recovery import common, rollout
    from research.fte_followup.recovery_validation import ResetGuard

    resets = sorted(read(RESET_POOL)["resets"], key=lambda item: item["seed"])[:20]
    result_root = RUN / "evaluation"
    models = [(origin, readout_name, seed) for origin in c["cells_origins"] for readout_name in c["cells_readouts"] for seed in c["paired_head_seeds"]]
    all_rows = {}
    backend = RealBackend("cuda")
    try:
        for origin, readout_name, seed in models:
            guard(c, stage_started, 4800, "development evaluation")
            name = f"{origin}_{readout_name}_seed{seed}"
            model_dir = RUN / "models" / name
            server = FormalServer(origin, readout_name, seed, model_dir)
            rows = []
            try:
                for entry in resets:
                    guard(c, stage_started, 4800, "development evaluation")
                    key = f"{name}|home|{entry['seed']}"
                    saved = common.episode_unit(result_root / name, "episodes", key)
                    if saved:
                        rows.append(saved[0]); continue
                    reset_guard = ResetGuard(backend, entry["initial_state_sha256"])
                    row, arrays = rollout.trajectory(reset_guard, server, condition=common.condition_for_cell("home"), reset_seed=entry["seed"], inference_seed=1000000 + entry["seed"], mode="h6", horizon=6, executed_length=6, max_steps=1000, record_images=False)
                    if not row["valid"]:
                        raise ValueError("invalid development reset; not a policy failure")
                    row.update(model=name, initial_state_sha256=entry["initial_state_sha256"], teacher_online_queries=0, first_success_step=row["steps"] if row["success"] else None)
                    common.episode_unit(result_root / name, "episodes", key, row=row, arrays=arrays)
                    rows.append(row)
            finally:
                server.close()
            successes = sum(int(row["success"]) for row in rows)
            all_rows[name] = {"rows": rows, "count": len(rows), "successes": successes, "success_rate": successes / len(rows)}
            write_json(result_root / name / "RESULT.json", {"status": "COMPLETE", "model": name, **all_rows[name], "scope": "opened P1 development only"})
    finally:
        backend.close()
    write_json(RUN / "DEVELOPMENT_RESULT.json", {"status": "COMPLETE", "models": all_rows, "scope": "development only; no independent confirmation"})


def launch():
    c = read(RUN / "CONTRACT_FROZEN.json")
    if c.get("status") != "FROZEN_DEVELOPMENT_CONTRACT":
        raise ValueError("formal contract not frozen")
    if not (RUN / "BATCH_PLAN.npy").is_file():
        raise FileNotFoundError("run prepare first")
    batch_plan = np.load(RUN / "BATCH_PLAN.npy", allow_pickle=False)
    stage_started = time.monotonic()
    write_json(RUN / "LAUNCH.json", {"status": "RUNNING", "contract_sha256": sha(RUN / "CONTRACT_FROZEN.json"), "batch_plan_sha256": sha(RUN / "BATCH_PLAN.npy"), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    try:
        for origin in c["cells_origins"]:
            for readout_name in c["cells_readouts"]:
                for seed in c["paired_head_seeds"]:
                    train_model(c, origin, readout_name, seed, batch_plan, stage_started)
        evaluate(c, stage_started)
        write_json(RUN / "LAUNCH.json", {"status": "COMPLETE", "contract_sha256": sha(RUN / "CONTRACT_FROZEN.json"), "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    except BaseException as error:
        write_json(RUN / "LAUNCH.json", {"status": "INCOMPLETE", "error_type": type(error).__name__, "error": str(error), "contract_sha256": sha(RUN / "CONTRACT_FROZEN.json")})
        raise


def status():
    print(json.dumps({"run": str(RUN), "exists": RUN.exists(), "contract": read(RUN / "CONTRACT_FROZEN.json") if (RUN / "CONTRACT_FROZEN.json").exists() else None, "launch": read(RUN / "LAUNCH.json") if (RUN / "LAUNCH.json").exists() else None}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "launch", "status"))
    args = parser.parse_args()
    if args.command == "prepare": prepare()
    elif args.command == "launch": launch()
    else: status()
