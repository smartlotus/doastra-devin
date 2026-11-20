"""Read-only teacher-frame diagnostics for the fixed failed cohort checkpoint."""
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from manipulation_lab.learning import load_checkpoint, model, TrainSpec
from manipulation_lab.dataset import ChunkDataset, verify_dataset
from manipulation_lab.storage import read_json


def main():
    import torch
    torch.set_num_threads(2)
    state = load_checkpoint(ROOT / "runs/training/cube_place_act_a/checkpoints/step_003000")
    spec = TrainSpec(**{**state["train_spec"], "device": "cpu"})
    policy = model(spec, 128)
    policy.load_state_dict(state["model"])
    policy.eval()
    bundle = verify_dataset(state["dataset"])
    result = {}
    for split in ("train", "validation"):
        dataset = ChunkDataset(state["dataset"], split, spec.chunk_size, bundle=bundle)
        actual, predicted, phases = [], [], []
        for i, row in enumerate(dataset.rows[:4]):
            source = Path(row["source_run"]) / "episodes" / f"{row['source_index']:03d}" / "trace.npz"
            with np.load(source, allow_pickle=False) as raw:
                phase = raw["phase"].copy()
            for start in range(0, row["frames"], 16):
                times = list(range(start, min(start + 16, row["frames"])))
                batch = dataset.batch([(i, t) for t in times], "cpu")
                with torch.no_grad():
                    prediction = policy.predict_action_chunk(batch)[:, 0].numpy()
                prediction = prediction * np.asarray(bundle["stats"]["action"]["std"]) + bundle["stats"]["action"]["mean"]
                predicted.extend(prediction)
                actual.extend(dataset.arrays[i]["action"][times])
                phases.extend(phase[times])
        a, p, phases = np.asarray(actual), np.asarray(predicted), np.asarray(phases)
        result[split] = {"frames": len(a), "mae": np.abs(a - p).mean(0).tolist(),
                         "movement_fraction": (np.abs(a) > .2).mean(0).tolist(),
                         "by_phase": {str(phase): {"n": int((phases == phase).sum()),
                             "target_mean": a[phases == phase].mean(0).tolist(),
                             "prediction_mean": p[phases == phase].mean(0).tolist()} for phase in np.unique(phases)}}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
