"""Actual small config/input/tensor validation; never a pi0 model construction."""
from pathlib import Path
import argparse
import json
import tempfile
from dataclasses import asdict
import torch
from .core import Input, Processor, make_config, masked_task_loss, read, sha, strict_load, write


def run(root):
    root = Path(root).resolve()
    source = Input(root / "input")
    cfg = make_config(root / "base/config.json")
    checks = {}
    with tempfile.TemporaryDirectory(dir=root) as temp:
        from lerobot.configs.policies import PreTrainedConfig
        cfg.save_pretrained(temp)
        restored = PreTrainedConfig.from_pretrained(temp, local_files_only=True)
        assert asdict(restored) == asdict(cfg)
        checks["native_config_roundtrip"] = True
        proc = Processor(source.manifest["stats"])
        facts = []
        for cursor in range(3):
            raw = source.raw(cursor)
            batch = proc(raw)
            delta = (proc.inverse_action(batch["action"]) - torch.as_tensor(raw["action"])).abs().max().item()
            assert delta < 1e-7
            assert batch["observation.state"].shape == (1, 5)
            assert batch["action"].shape == (1, 16, 2)
            assert all(batch[k].shape == (1, 3, 224, 224) for k in ("observation.images.cam_top", "observation.images.cam_side"))
            assert batch["action_is_pad"].sum().item() == (15 if cursor == 2 else 0)
            facts.append(dict(anchor=source.manifest["anchors"][cursor], valid_count=int((~batch["action_is_pad"]).sum()),
                              inverse_max_abs=delta, image_range=[float(batch["observation.images.cam_top"].min()), float(batch["observation.images.cam_top"].max())]))
        checks["actual_real_input_three_anchors"] = facts
        residuals = torch.arange(2*16*32, dtype=torch.float32).reshape(2, 16, 32).requires_grad_()
        mask = torch.tensor([[False]*16, [False]+[True]*15])
        baseline = masked_task_loss(residuals, mask)
        changed = residuals.detach().clone()
        changed[..., 2:] = float("nan")
        changed[1, 1:, :2] = float("nan")
        assert torch.equal(baseline, masked_task_loss(changed, mask))
        changed[0, 0, 0] += 2
        assert not torch.equal(baseline, masked_task_loss(changed, mask))
        baseline.mean().backward()
        assert torch.isfinite(residuals.grad).all()
        assert residuals.grad[..., 2:].count_nonzero() == 0
        assert residuals.grad[1, 1:].count_nonzero() == 0
        assert residuals.grad[0, 0, 0] > 0
        try: masked_task_loss(residuals, torch.ones((2,16), dtype=torch.bool))
        except ValueError: pass
        else: raise AssertionError("All-pad must reject")
        checks["true_2D_time_mask_gradient_and_allpad"] = True
        # Exercise fail-loud loading with real safetensors, no pi0 allocation.
        from safetensors.torch import save_file
        fixture = torch.nn.Module()
        fixture.model = torch.nn.Linear(2, 2)
        weights = Path(temp) / "weights.safetensors"
        save_file({k: v.detach().clone() for k,v in fixture.model.state_dict().items()}, str(weights))
        loaded = strict_load(fixture, weights, sha(weights))
        assert loaded["all_values_checked"]
        try: strict_load(fixture, weights, "0"*64)
        except ValueError: pass
        else: raise AssertionError("Wrong SHA accepted")
        incomplete = Path(temp) / "incomplete.safetensors"
        save_file({"weight": fixture.model.weight.detach().clone()}, str(incomplete))
        try: strict_load(fixture, incomplete, sha(incomplete))
        except ValueError: pass
        else: raise AssertionError("Missing pretrained key accepted")
        checks["real_safetensors_strict_loader_fixture_not_pi0_weights"] = True
    result = dict(status="CPU_CONFIG_REAL_INPUT_AND_TASK_LOSS_PASS",
        checks=checks, model_constructions=0, pretrained_pi0_loads=0, optimizer_updates=0,
        tokenizer_actual="NOT_RUN_ASSET_NOT_BOUND", actual_model_loss="NOT_RUN",
        notes="Tensor reduction and small loader fixture are not full pi0 forward/loading evidence")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run(args.root)
    write(args.output, result)
    print(json.dumps(result))
