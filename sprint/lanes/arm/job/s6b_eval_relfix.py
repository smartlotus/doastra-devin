"""S3 eval child: re-evaluate cloud-available weights on S2-passed conditions, no early termination.

Runs inside the restored venv on this VM (CPU torch + MUJOCO_GL=glfw software render)
or on Colab. Controlled by env vars:

  S3_POLICY      act_a0 | diffusion            (default act_a0)
  S3_CELLS       comma list of condition ids    (default home)
  S3_SEEDS       "A-B" half-open reset-seed range (default 31000-31020)
  S3_HORIZON     int, default 600
  S3_RENDER      always | ondemand              (default always)
  S3_DDIM_STEPS  int; diffusion only: swap noise_scheduler to DDIM with N steps
  S3_EQUIV       "N": equivalence mode — run N episodes ondemand vs always, compare
                 block trajectories bit-exact, print verdict, exit
  S3_TIME        "N": timing decomposition on first N episodes only, exit
  S3_DEVICE      cpu | cuda                     (default cpu)
  S3_CKPT_ACT    path to a trained ACT checkpoint dir (lerobot save_pretrained):
                 redirects backend.paths['act']; skips the registered-final sha gate
  S3_POLICY_ID   row field override (default ACT_LEGACY/DP_LEGACY)
  S3_TRAIN_SEED  int, row field override (default null)
  S3_ARM         arm name, row field override (default LEGACY)
  S3_RUN_ID      run_id override

Args: SOURCE_ROOT PROJ_ROOT OUT_DIR
"""
import hashlib, json, os, random, sys, time
from pathlib import Path

SRC, PROJ, OUT = map(Path, sys.argv[1:4])

RT = PROJ / ".runtime"
for k, v in {
    "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HF_DATASETS_CACHE": "hf/datasets",
    "TORCH_HOME": "cache/torch", "TORCH_EXTENSIONS_DIR": "torch_ext",
    "MPLCONFIGDIR": "mpl", "XDG_CACHE_HOME": "cache", "TEMP": "tmp", "TMP": "tmp",
    "TMPDIR": "tmp", "CUDA_CACHE_PATH": "cuda_cache", "NUMBA_CACHE_DIR": "numba",
}.items():
    (RT / v).mkdir(parents=True, exist_ok=True)
    os.environ[k] = str(RT / v)
os.environ["HF_HUB_OFFLINE"] = "1"
os.chdir(PROJ)
sys.path.insert(0, str(SRC / "work/pushT-so100/src"))
sys.path.insert(0, str(PROJ / "src"))
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import torch

CKPT_ACT = os.environ.get("S3_CKPT_ACT")
# registered ACT final_model sha gate (same as S1); bypassed when a trained
# checkpoint is supplied via S3_CKPT_ACT
final = SRC / "work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model"
FINAL_SHA = "3a8218ade8800edaf03f92be53caaaa8d7e653ef202f7acaf6a89a1323d9ab3d"
if not CKPT_ACT and (not (final / "model.safetensors").is_file() or \
        hashlib.sha256((final / "model.safetensors").read_bytes()).hexdigest() != FINAL_SHA):
    raise SystemExit("registered final_model missing or sha256 mismatch")
if os.environ.get("S3_POLICY", "act_a0") == "diffusion":
    DP_SHA = "db77f7246d85489a0c47b699c0926f8bc0855b3b60faa68bbf4ff8a884bc6a14"
    _dp = SRC / "work/models/so100-pusht-diffusion/model.safetensors"
    if not _dp.is_file() or hashlib.sha256(_dp.read_bytes()).hexdigest() != DP_SHA:
        raise SystemExit("registered DP_LEGACY weights missing or sha256 mismatch")

import spatial.core as core
core.SOURCE = SRC
from spatial.backend import RealBackend
sys.path.insert(0, str(Path(__file__).parent / "lib"))
import goalmetrics as gm

GIT_SHA = "74363c3e2e69ff2e43dbcb2d9aa88a88f5adf4b0"
KIND_MAP = {"home": "home", "target": "goal", "object": "object", "joint": "joint"}
POLICY_ID = {"act_a0": "ACT_LEGACY", "diffusion": "DP_LEGACY"}

POLICY = os.environ.get("S3_POLICY", "act_a0")
ROW_POLICY_ID = os.environ.get("S3_POLICY_ID", POLICY_ID[POLICY])
_ts = os.environ.get("S3_TRAIN_SEED", "")
ROW_TRAIN_SEED = int(_ts) if _ts else None
ROW_ARM = os.environ.get("S3_ARM", "LEGACY")
HORIZON = int(os.environ.get("S3_HORIZON", "600"))
RENDER = os.environ.get("S3_RENDER", "always")
DEVICE = os.environ.get("S3_DEVICE", "cpu")
_dd = os.environ.get("S3_DDIM_STEPS", "")
DDIM_STEPS = int(_dd) if _dd else None
CELL_IDS = os.environ.get("S3_CELLS", "home").split(",")
_sr = os.environ.get("S3_SEEDS", "31000-31020").split("-")
SEEDS = list(range(int(_sr[0]), int(_sr[1])))
RUN_ID = os.environ.get("S3_RUN_ID") or \
    f"s3_{POLICY}_{RENDER}{'_ddim'+str(DDIM_STEPS) if DDIM_STEPS else ''}"

ALL_CONDS = {c["id"]: c for c in core.conditions()}


def js(o):
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(str(type(o)))


def goal_metrics(hits_cur, hits_home):
    def first(x):
        return next((t for t, h in enumerate(x, 1) if h), None)

    def hold10(x):
        streak = best = 0
        for h in x:
            streak = streak + 1 if h else 0
            best = max(best, streak)
        return best >= 10
    return {
        "hit_current_first": first(hits_cur) is not None,
        "hit_current_hold10": hold10(hits_cur),
        "hit_current_final": bool(hits_cur[-1]),
        "hit_home_first": first(hits_home) is not None,
        "hit_home_hold10": hold10(hits_home),
        "hit_home_final": bool(hits_home[-1]),
        "t_first_current": first(hits_cur),
        "t_first_home": first(hits_home),
    }


def make_backend(variant):
    if DEVICE == "cpu":
        # saved processors pin device='cuda'; on a CPU host substitute a
        # get_safe_torch_device that falls back instead of asserting.
        import lerobot.processor.device_processor as _dp_mod
        _orig_dev = _dp_mod.get_safe_torch_device
        def _dev(try_device, log=False):
            try:
                return _orig_dev(try_device, log)
            except AssertionError:
                return torch.device("cpu")
        _dp_mod.get_safe_torch_device = _dev
    backend = RealBackend(device=DEVICE)
    if CKPT_ACT:
        backend.paths["act"] = Path(CKPT_ACT).resolve()
    backend.load(variant)
    if os.environ.get("S3_ACTION") == "rel":
        # EE-relative arm: wrap the ACT policy so each popped delta is decoded
        # against the chunk's FK anchor; the wrapper applies post itself, so the
        # serving bundle's post becomes an identity pass-through.
        sys.path.insert(0, str(PROJ))
        from research.generalization.ee_reference_rc0 import (
            EeFK, EeRelativeActPolicy)
        policy, pre, post, ptype = backend.bundle
        # S6b fix: the FK anchor must be recovered with the CHECKPOINT's training
        # stats (the same stats the input normalization uses), not the legacy
        # dataset meta stats — the mismatch cost 52-73mm of anchor error.
        from safetensors import safe_open
        _ck = Path(backend.paths["act"]).resolve()
        _sp = _ck / "policy_preprocessor_step_3_normalizer_processor.safetensors"
        with safe_open(str(_sp), framework="numpy") as _f:
            _mean = _f.get_tensor("observation.state.mean")
            _std = _f.get_tensor("observation.state.std")
        _stats = {"observation.state": {"mean": _mean, "std": _std}}
        wrapped = EeRelativeActPolicy(
            policy, post, _stats,
            EeFK(core.source_files()["xml"]))
        backend.bundle = (wrapped, pre, lambda t: t, ptype)
    policy = backend.bundle[0]
    if DDIM_STEPS and backend.bundle[3] == "diffusion":
        from diffusers.schedulers.scheduling_ddim import DDIMScheduler
        inner = getattr(policy, "diffusion", policy)  # wrapper vs inner model
        cfg = policy.config
        inner.noise_scheduler = DDIMScheduler(
            num_train_timesteps=cfg.num_train_timesteps,
            beta_schedule=getattr(cfg, "beta_schedule", "squaredcos_cap_v2"),
            clip_sample=getattr(cfg, "clip_sample", True),
            prediction_type=getattr(cfg, "prediction_type", "epsilon"))
        inner.num_inference_steps = DDIM_STEPS
        assert inner.num_inference_steps == DDIM_STEPS
        print(f"[s3] diffusion sampler -> DDIM{DDIM_STEPS}", flush=True)
    # on-demand render patch: physics never reads rendered pixels, so skipping
    # render cannot change trajectories; verified bit-exact by --equiv mode.
    env = backend.env
    orig_go = env.get_observation
    env._frame_on = True

    def go():
        if env._frame_on or getattr(env, "_obs", None) is None or "cam_top" not in env._obs:
            return orig_go()
        obs = dict(env._obs)
        obs.update({n: float(env.data.qpos[j]) for n, j in zip(env.act_names, env.act_ids)})
        env._obs = obs
        return obs
    env.get_observation = go
    return backend


def queue_empty(backend):
    """Will the next backend.action() actually run inference?"""
    ptype = backend.bundle[3]
    if ptype != "act":
        return True
    p = backend.bundle[0]
    inner = getattr(p, "policy", p)  # unwrap EeRelativeActPolicy for S3_ACTION=rel
    q = getattr(inner, "_action_queue", None)
    return q is None or len(q) == 0


def run_episode(backend, cond, seed, capture_trace=None):
    """capture_trace: optional dict(list) for equiv mode."""
    policy = backend.bundle[0]
    inference_seed = 1_000_000 + seed
    backend.env.max_steps = HORIZON
    backend.env._frame_on = True
    obs = backend.reset(cond, seed)
    policy.reset()
    backend.action(obs)  # warmup outside measured rollout
    random.seed(inference_seed)
    np.random.seed(inference_seed % (2 ** 32))
    torch.manual_seed(inference_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(inference_seed)
    obs = backend.reset(cond, seed)
    policy.reset()
    th = backend.truth(obs)
    initial = bool(th["dxy"] <= 0.015 and th["yaw_error_deg"] <= 5)
    if capture_trace is not None:
        capture_trace["rows"].append({"t": 0, **th})
    hits_cur, hits_home, lat = [], [], []
    t_pol = t_ren = t_other = 0.0
    # goal delta for home-position scoring: object cells shift the block, not the goal
    gdelta = cond["delta"] if cond["kind"] in ("target", "joint") else [0, 0]
    tgt_home = np.asarray(th["target_xy"]) - np.asarray(gdelta, dtype=float)
    t0 = time.perf_counter()
    for t in range(1, HORIZON + 1):
        a, ms = backend.action(obs)
        lat.append(ms)
        t_pol += ms
        env = backend.env
        env._frame_on = (RENDER == "always") or queue_empty(backend)
        ts = time.perf_counter()
        obs, _, _, _, _ = env.step(a)
        t_step = (time.perf_counter() - ts) * 1000
        th = backend.truth(obs)
        hits_cur.append(bool(th["dxy"] <= 0.015 and th["yaw_error_deg"] <= 5))
        dh = float(np.linalg.norm(np.asarray(th["block_xy"]) - tgt_home))
        hits_home.append(bool(dh <= 0.015 and th["yaw_error_deg"] <= 5))
        if capture_trace is not None:
            capture_trace["rows"].append({"t": t, **th})
        # render time attributed: env._obs rendered inside step iff flag was on
        t_ren += env._last_render_ms
        t_other += t_step - env._last_render_ms
    wall = time.perf_counter() - t0
    gm_out = goal_metrics(hits_cur, hits_home)
    delta = np.asarray(cond["delta"], dtype=float)
    obj_shift = delta.tolist() if cond["kind"] in ("object", "joint") else [0, 0]
    row = {
        "platform": "so100_mujoco", "run_id": RUN_ID, "git_sha": GIT_SHA,
        "policy_id": ROW_POLICY_ID, "arm": ROW_ARM, "train_seed": ROW_TRAIN_SEED,
        "kind": KIND_MAP[cond["kind"]], "cell_id": cond["id"],
        "g": delta.tolist() if cond["kind"] in ("target", "joint") else [0, 0],
        "object_shift": obj_shift,
        "reset_seed": seed, "inference_seed": inference_seed,
        "valid": (not initial), "horizon": HORIZON, **gm_out,
        "legacy_first_hit": next((i for i, h in enumerate(hits_cur, 1) if h), None) is not None,
        "endpoint": [round(float(x), 5) for x in (np.asarray(th["block_xy"]) - tgt_home)],
        "wall_s": round(wall, 3), "steps": HORIZON,
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "ms_policy_total": round(t_pol, 1), "ms_render_total": round(t_ren, 1),
        "ms_other_total": round(t_other, 1),
    }
    errs = gm.row_errors(row)
    if errs:
        raise ValueError(f"row_errors {cond['id']} seed={seed}: {errs}")
    return row


def attach_render_timer(backend):
    env = backend.env
    orig_go = env.get_observation  # already on-demand patched
    def go():
        t = time.perf_counter()
        obs = orig_go()
        env._last_render_ms = (time.perf_counter() - t) * 1000 if env._frame_on else 0.0
        if not env._frame_on:
            env._last_render_ms = 0.0
        return obs
    env.get_observation = go


def main():
    conds = [ALL_CONDS[c] for c in CELL_IDS]
    equiv_n = os.environ.get("S3_EQUIV")
    time_n = os.environ.get("S3_TIME")

    backend = make_backend(POLICY)
    attach_render_timer(backend)
    torch.set_num_threads(int(os.environ.get("S3_TORCH_THREADS", "4")))

    if equiv_n:
        n = int(equiv_n)
        global RENDER
        verdict = {"n": n, "cells": CELL_IDS, "policy": POLICY, "identical": True, "mismatches": []}
        for cond in conds:
            for seed in SEEDS[:n]:
                traces = {}
                for mode in ("always", "ondemand"):
                    RENDER = mode
                    cap = {"rows": []}
                    run_episode(backend, cond, seed, cap)
                    traces[mode] = cap["rows"]
                a, b = traces["always"], traces["ondemand"]
                same = all(
                    np.array_equal(np.asarray(x["block_xy"]), np.asarray(y["block_xy"]))
                    and x["block_yaw"] == y["block_yaw"]
                    for x, y in zip(a, b)) and len(a) == len(b)
                if not same:
                    verdict["identical"] = False
                    verdict["mismatches"].append(f"{cond['id']}:{seed}")
        print(json.dumps(verdict), flush=True)
        (OUT / "s3_equiv.json").write_text(json.dumps(verdict, indent=1))
        print("EQUIV_PASS" if verdict["identical"] else "EQUIV_FAIL", flush=True)
        return

    if time_n:
        conds = conds[:1]
        SEEDS[:] = SEEDS[:int(time_n)]
    rows = []
    ef = open(OUT / f"s3_episodes_{RUN_ID}.jsonl", "w")
    for cond in conds:
        for seed in SEEDS:
            row = run_episode(backend, cond, seed)
            rows.append(row)
            ef.write(json.dumps(row, default=js) + "\n")
            ef.flush()
            print(f"[s3] {cond['id']} seed={seed} first={row['t_first_current']} "
                  f"wall={row['wall_s']:.0f}s pol={row['ms_policy_total']/HORIZON:.0f} "
                  f"ren={row['ms_render_total']/HORIZON:.0f} oth={row['ms_other_total']/HORIZON:.0f}ms",
                  flush=True)
    ef.close()
    valid = [r for r in rows if r["valid"]]
    summary = {
        "platform": "so100_mujoco", "run_id": RUN_ID, "git_sha": GIT_SHA,
        "policy_id": ROW_POLICY_ID, "n_episodes": len(rows), "horizon": HORIZON,
        "cells": CELL_IDS, "seeds": SEEDS, "render": RENDER, "device": DEVICE,
        "ddim_steps": DDIM_STEPS,
        "per_cell": {
            c["id"]: {
                "n": sum(1 for r in valid if r["cell_id"] == c["id"]),
                "hit_first": sum(1 for r in valid if r["cell_id"] == c["id"] and r["hit_current_first"]),
                "hit_hold10": sum(1 for r in valid if r["cell_id"] == c["id"] and r["hit_current_hold10"]),
                "hit_final": sum(1 for r in valid if r["cell_id"] == c["id"] and r["hit_current_final"]),
            } for c in conds},
        "timing_per_step": {
            "policy_ms": float(np.mean([r["ms_policy_total"] for r in rows])) / HORIZON,
            "render_ms": float(np.mean([r["ms_render_total"] for r in rows])) / HORIZON,
            "other_ms": float(np.mean([r["ms_other_total"] for r in rows])) / HORIZON,
        },
        "wall_s_total": sum(r["wall_s"] for r in rows),
        "standard": gm.standard_summary(rows),
        "env": {"python": sys.version.split()[0], "torch": torch.__version__,
                "device": DEVICE, "mujoco_gl": os.environ.get("MUJOCO_GL")},
    }
    (OUT / f"s3_summary_{RUN_ID}.json").write_text(json.dumps(summary, indent=1, default=js))
    if time_n:
        return
    print(json.dumps({k: summary[k] for k in ("run_id", "per_cell", "timing_per_step")},
                     indent=1, default=js), flush=True)


main()
