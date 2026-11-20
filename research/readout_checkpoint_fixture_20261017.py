"""CPU-only one-step checkpoint continuity fixture; never a scientific run."""
from pathlib import Path
import hashlib
import io
import json
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def state_digest(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_kind(kind):
    from research.readout_full_cost_20261017 import make_readout
    from research.skill_recovery import teacher_feature_bridge as bridge

    torch.set_num_threads(2)
    torch.manual_seed(6101)
    readout = make_readout(kind).cpu()
    torch.manual_seed(6101)
    head = bridge.build_head(266, {"head": {"hidden": 256}}).cpu()
    optimizer = torch.optim.AdamW([*readout.parameters(), *head.parameters()], lr=3e-4)
    torch.manual_seed(6102)
    fmap = torch.randn(64, 4, 512, 7, 7)
    state = torch.randn(64, 2, 5)
    target = torch.randn(64, 6, 2)
    sampler = {"epoch": 0, "cursor": 0, "permutation_seed": 806101}

    def step(model_readout, model_head, opt, batch_start):
        x = fmap[batch_start:batch_start + 32].reshape(-1, 512, 7, 7)
        z_img = model_readout(x).reshape(32, 2, 128)
        z = torch.cat([state[batch_start:batch_start + 32], z_img], dim=-1).flatten(1)
        loss = torch.nn.functional.smooth_l1_loss(model_head(z), target[batch_start:batch_start + 32], beta=.02)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return float(loss.detach())

    step(readout, head, optimizer, 0)
    sampler["cursor"] = 32
    payload = {
        "schema": "synthetic-one-step-full-state-fixture-v1",
        "synthetic_zero_state": False,
        "fixture_only": True,
        "model": {"readout": readout.state_dict(), "head": head.state_dict()},
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "sampler": sampler,
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    serialized = buffer.getvalue()
    restored = torch.load(io.BytesIO(serialized), map_location="cpu", weights_only=False)
    resumed_readout = make_readout(kind).cpu()
    resumed_head = bridge.build_head(266, {"head": {"hidden": 256}}).cpu()
    resumed_optimizer = torch.optim.AdamW([*resumed_readout.parameters(), *resumed_head.parameters()], lr=3e-4)
    resumed_readout.load_state_dict(restored["model"]["readout"])
    resumed_head.load_state_dict(restored["model"]["head"])
    resumed_optimizer.load_state_dict(restored["optimizer"])
    torch.set_rng_state(restored["torch_rng"])
    resumed_loss = step(resumed_readout, resumed_head, resumed_optimizer, restored["sampler"]["cursor"])

    # The uninterrupted continuation uses a separate clone of the post-step state.
    reference_readout = make_readout(kind).cpu()
    reference_head = bridge.build_head(266, {"head": {"hidden": 256}}).cpu()
    reference_optimizer = torch.optim.AdamW([*reference_readout.parameters(), *reference_head.parameters()], lr=3e-4)
    reference_readout.load_state_dict(payload["model"]["readout"])
    reference_head.load_state_dict(payload["model"]["head"])
    reference_optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng"])
    reference_loss = step(reference_readout, reference_head, reference_optimizer, payload["sampler"]["cursor"])
    model_diff = max(
        max((a - b).abs().max().item() for a, b in zip(resumed_readout.state_dict().values(), reference_readout.state_dict().values())),
        max((a - b).abs().max().item() for a, b in zip(resumed_head.state_dict().values(), reference_head.state_dict().values())),
    )
    optimizer_entries = len(restored["optimizer"].get("state", {}))
    return {
        "kind": kind,
        "serialized_bytes": len(serialized),
        "checkpoint_sha256": sha_bytes(serialized),
        "optimizer_state_entries_after_one_step": optimizer_entries,
        "reference_next_loss": reference_loss,
        "resumed_next_loss": resumed_loss,
        "next_loss_abs_diff": abs(reference_loss - resumed_loss),
        "next_state_max_abs_diff": model_diff,
        "sampler_cursor": restored["sampler"]["cursor"],
        "roundtrip": model_diff == 0.0 and reference_loss == resumed_loss,
    }


if __name__ == "__main__":
    result = {"status": "COMPLETE_CPU_FIXTURE", "scientific_endpoint": False, "cells": [run_kind("GAP"), run_kind("spatial")]}
    out = ROOT / "reports/readout_checkpoint_fixture_20261017"
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
