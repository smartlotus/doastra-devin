#!/usr/bin/env python3
"""P4 dataset: lerobot/pusht v3 (parquet + av1 mp4) decoded once to memory.

Frames: uint8 (N,96,96,3). state/action in PushT sim units (0-512).
Axes: gym_pusht renders sim coords directly (agent sim (x,y) lands at pixel
(x*96/512, y*96/512) — verified against the rendered agent blob), so an
image shift of (dx, dy) corresponds to sim_delta = (dx, dy) * 512/96.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

SIM_PER_IMG = 512.0 / 96.0


def load_pusht(cache_dir: str = "/content/pub/data"):
    """Return dict(images uint8 [N,96,96,3], state [N,2], action [N,2],
    episode_index, frame_index)."""
    from huggingface_hub import hf_hub_download

    pq = hf_hub_download("lerobot/pusht", "data/chunk-000/file-000.parquet",
                         repo_type="dataset", cache_dir=cache_dir)
    mp4 = hf_hub_download("lerobot/pusht",
                          "videos/observation.image/chunk-000/file-000.mp4",
                          repo_type="dataset", cache_dir=cache_dir)
    df = pd.read_parquet(pq)
    import av
    frames = []
    with av.open(mp4) as c:
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
    images = np.stack(frames)
    # dataset rows are stored episode-major; index alignment is by row order
    return {"images": images,
            "state": np.stack(df["observation.state"].to_numpy()).astype(np.float32),
            "action": np.stack(df["action"].to_numpy()).astype(np.float32),
            "episode_index": df["episode_index"].to_numpy(),
            "frame_index": df["frame_index"].to_numpy()}


def build_windows(data, n_obs=2, horizon=16):
    """Valid anchor indices t: obs t-1..t and action t..t+15 inside one episode."""
    ep = data["episode_index"]
    out = []
    for e in np.unique(ep):
        idx = np.flatnonzero(ep == e)          # already frame_index-ordered
        lo, hi = idx[0] + (n_obs - 1), idx[-1] - (horizon - 1)
        out.extend(range(lo, hi + 1))
    return np.asarray(out, dtype=np.int64)


def translate_image(img: np.ndarray, dx: int, dy: int,
                    fill: tuple = (0, 0, 0)) -> np.ndarray:
    """Shift a HWC uint8 image by (dx, dy) px; vacated border gets `fill`."""
    h, w = img.shape[:2]
    canvas = np.empty_like(img)
    canvas[:] = np.asarray(fill, dtype=np.uint8)
    x0, x1 = max(0, dx), min(w, w + dx)
    y0, y1 = max(0, dy), min(h, h + dy)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = img[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return canvas


def sample_batch(data, windows, arm: str, rng: np.random.Generator,
                 device: str, batch_size: int = 256,
                 max_shift_px: int = 72):
    """One training batch as raw (unnormalized) tensors — policy normalizes
    internally. Keys: observation.image (B,2,C,H,W float [0,1]),
    observation.state (B,2,2), action (B,16,2), action_is_pad (B,16)."""
    import torch
    ts = rng.choice(windows, size=batch_size)
    imgs = np.stack([data["images"][t - 1:t + 1] for t in ts])     # (B,2,96,96,3)
    states = np.stack([data["state"][t - 1:t + 1] for t in ts])    # (B,2,2)
    actions = np.stack([data["action"][t:t + 16] for t in ts])     # (B,16,2)

    if arm in ("INV", "EQ"):
        ds = rng.integers(-max_shift_px, max_shift_px + 1, size=(len(ts), 2))
        out = []
        for i, (dx, dy) in enumerate(ds):
            fill = imgs[i][0, 0].tolist()  # arena background from corner pixel
            out.append(np.stack([translate_image(im, int(dx), int(dy), fill)
                                 for im in imgs[i]]))
        imgs = np.stack(out)
        if arm == "EQ":
            d_sim = ds.astype(np.float32) * SIM_PER_IMG
            states = states + d_sim[:, None, :]
            actions = actions + d_sim[:, None, :]

    b = {
        "observation.image": torch.from_numpy(
            imgs.transpose(0, 1, 4, 2, 3)).float().div_(255.0),
        "observation.state": torch.from_numpy(states),
        "action": torch.from_numpy(actions),
        "action_is_pad": torch.zeros(len(ts), 16, dtype=torch.bool),
    }
    return {k: v.to(device) for k, v in b.items()}
