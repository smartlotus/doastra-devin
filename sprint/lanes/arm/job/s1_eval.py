"""S1 eval child (runs inside restored venv): verify registered final_model, run 20 full-horizon episodes.

Args: ckpt_zip act_config.json SOURCE_ROOT PROJ_ROOT OUT_DIR
"""
import hashlib, json, os, random, shutil, sys, time, zipfile
from pathlib import Path

ckpt_zip, cfg_path, SRC, PROJ, OUT = map(Path, sys.argv[1:6])

# check_runtime() requires every cache/env dir inside ROOT and cwd == ROOT.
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

# ---- final_model: require the registered 7-file artifact, never the .pt ----
# act_ckpt.zip's .pt (ENGINEERING_SERVING_ONLY_NOT_FORMAL96) converts to a
# degenerate policy (0/18, block never moves). s1_job.py restores the
# registered final_model before launching this child; refuse to run otherwise.
final = SRC / "work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model"
FINAL_SHA = "3a8218ade8800edaf03f92be53caaaa8d7e653ef202f7acaf6a89a1323d9ab3d"
_want = (final / "model.safetensors")
if not _want.is_file() or hashlib.sha256(_want.read_bytes()).hexdigest() != FINAL_SHA:
    raise SystemExit("registered final_model missing or sha256 mismatch; "
                     "run s1_job.py restore step (INPUTS/final_model or Drive token)")
for proc in ("policy_preprocessor.json", "policy_postprocessor.json"):
    if not (final / proc).is_file():
        raise SystemExit(f"final_model missing {proc}; RealBackend.load needs it")

import spatial.core as core
core.SOURCE = SRC
from spatial.backend import RealBackend

GIT_SHA = "74363c3e2e69ff2e43dbcb2d9aa88a88f5adf4b0"
HORIZON = 600
_sr = os.environ.get("S1_SEEDS", "31000-31020").split("-")
SEEDS = range(int(_sr[0]), int(_sr[1]))


def js(o):
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(str(type(o)))


def run():
    backend = RealBackend(device="cuda")
    backend.load("act_a0")
    print("[s1_eval] policy loaded: act_a0 (6 action steps, no TE)", flush=True)
    condition = {"id": "home", "kind": "home", "delta": (0.0, 0.0)}
    episodes = []
    tf = open(OUT / "s1_traces.jsonl", "w")
    ef = open(OUT / "s1_episodes.jsonl", "w")
    for i, seed in enumerate(SEEDS):
        inference_seed = 1_000_000 + seed
        backend.env.max_steps = HORIZON
        obs = backend.reset(condition, seed)
        backend.bundle[0].reset()
        backend.action(obs)  # warmup outside measured rollout
        random.seed(inference_seed)
        np.random.seed(inference_seed % (2 ** 32))
        torch.manual_seed(inference_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(inference_seed)
        obs = backend.reset(condition, seed)
        backend.bundle[0].reset()
        ep0 = backend.truth(obs)
        initial = bool(ep0["dxy"] <= 0.015 and ep0["yaw_error_deg"] <= 5)
        lat, hits, terms = [], [], []
        tf.write(json.dumps({"ep": i, "t": 0, **ep0}, default=js) + "\n")
        t0 = time.perf_counter()
        for t in range(1, HORIZON + 1):
            a, ms = backend.action(obs)
            lat.append(ms)
            obs, _, term, _, _ = backend.env.step(a)
            th = backend.truth(obs)
            hit = bool(th["dxy"] <= 0.015 and th["yaw_error_deg"] <= 5)
            if bool(term) != hit:
                raise ValueError("env terminated flag differs from truth predicate")
            hits.append(hit)
            terms.append(bool(term))
            tf.write(json.dumps({"ep": i, "t": t, **th}, default=js) + "\n")
        wall = time.perf_counter() - t0
        t_first = next((t for t, h in enumerate(hits, 1) if h), None)
        streak = hold = 0
        for h in hits:
            streak = streak + 1 if h else 0
            hold = max(hold, streak)
        t_first_legacy = next((t for t, x in enumerate(terms, 1) if x), None)
        th_last = th  # last truth of loop
        tgt0 = np.asarray(ep0["target_xy"])
        blk_last = np.asarray(th_last["block_xy"])
        dxy_last = (blk_last - tgt0).tolist()
        row = {
            "platform": "so100_mujoco",
            "run_id": "s1_home_act_a0",
            "git_sha": GIT_SHA,
            "policy_id": "ACT_LEGACY",
            "arm": "LEGACY",
            "train_seed": None,
            "kind": "home",
            "g": [0, 0],
            "object_shift": [0, 0],
            "reset_seed": seed,
            "inference_seed": inference_seed,
            "valid": (not initial),
            "horizon": HORIZON,
            "hit_current_first": t_first is not None,
            "hit_current_hold10": hold >= 10,
            "hit_current_final": bool(hits[-1]),
            "hit_home_first": t_first is not None,
            "hit_home_hold10": hold >= 10,
            "hit_home_final": bool(hits[-1]),
            "t_first_current": t_first,
            "t_first_home": t_first,
            "legacy_first_hit": t_first_legacy is not None,
            "t_first_legacy": t_first_legacy,
            "endpoint": [round(float(dxy_last[0]), 5), round(float(dxy_last[1]), 5)],
            "wall_s": round(wall, 3),
            "steps": HORIZON,
            "latency_ms_p50": float(np.percentile(lat, 50)),
            "latency_ms_p95": float(np.percentile(lat, 95)),
        }
        episodes.append(row)
        ef.write(json.dumps(row, default=js) + "\n")
        ef.flush()
        print(f"[s1_eval] ep{i:02d} seed={seed} first={t_first} legacy={t_first_legacy} "
              f"hold={hold} wall={wall:.1f}s", flush=True)
    tf.close()
    n = len(episodes)
    valid_eps = [e for e in episodes if e["valid"]]
    succ = sum(1 for e in valid_eps if e["hit_current_first"])
    legacy = sum(1 for e in valid_eps if e["legacy_first_hit"])
    # shared sprint metrics (vendored copy of sprint/lib/goalmetrics.py)
    sys.path.insert(0, str(Path(__file__).parent / "lib"))
    import goalmetrics as gm
    standard = gm.standard_summary(episodes)
    summary = {
        "platform": "so100_mujoco", "run_id": "s1_home_act_a0", "git_sha": GIT_SHA,
        "policy_id": "ACT_LEGACY", "n_episodes": n, "horizon": HORIZON,
        "seeds": list(SEEDS), "criterion": "dxy<=0.015 and yaw_error_deg<=5",
        "hit_first_count": succ, "hit_first_rate": succ / max(1, len(valid_eps)),
        "legacy_first_hit_count": legacy, "legacy_first_hit_rate": legacy / max(1, len(valid_eps)),
        "wall_s_total": sum(e["wall_s"] for e in episodes),
        "wall_s_per_episode_mean": float(np.mean([e["wall_s"] for e in episodes])),
        "wall_s_per_episode_p95": float(np.percentile([e["wall_s"] for e in episodes], 95)),
        "control_step_ms_mean": 1000.0 * float(np.mean([e["wall_s"] for e in episodes])) / HORIZON,
        "policy_latency_ms_p50_mean": float(np.mean([e["latency_ms_p50"] for e in episodes])),
        "standard": standard,
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "mujoco_gl": os.environ.get("MUJOCO_GL"),
        },
    }
    (OUT / "s1_summary.json").write_text(json.dumps(summary, indent=1, default=js))
    print(json.dumps(summary, indent=1, default=js), flush=True)


run()
