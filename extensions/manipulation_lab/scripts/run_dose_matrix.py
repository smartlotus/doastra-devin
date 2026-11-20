"""Run the C4 nested-dose ladder on one frozen dataset, frozen recipe and frozen seeds.

Each arm differs from the others only in how many train episodes the optimiser sees (the dose
manifest); everything else - model, optimiser, seeds, home resets, channel contract - is frozen.
The pre-training baseline is shared because identical seeds and architecture give identical
initialisation. The teacher-frame dx gate is applied per arm afterwards by
scripts/diagnose_policy_20260923.py.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from manipulation_lab.dataset import verify_dataset  # noqa: E402
from manipulation_lab.evaluation import compare, evaluate  # noqa: E402
from manipulation_lab.learning import TrainSpec, train  # noqa: E402
from manipulation_lab.storage import file_hash, inside, read_json, write_json  # noqa: E402

GATE = {"dx_amplitude_ratio_min": .25, "dx_normalized_error_max": .75, "home_success_min": 1}

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--levels", nargs="+", type=int, required=True)
    parser.add_argument("--train-config", required=True, help="frozen recipe; dose is added per arm")
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--suffix", required=True,
                        help="identity suffix for the run/eval names, e.g. 20260925_003")
    args = parser.parse_args()
    frozen = read_json(args.freeze)
    if frozen.get("status") != "PREPARED_NOT_LAUNCHED" or frozen.get("spatial_permitted") is not False:
        raise ValueError("C4 matrix freeze is not a prepared, spatial-free identity")
    recipe = read_json(args.train_config)
    if "train_episode_manifest" in recipe:
        raise ValueError("The frozen recipe must not carry a dose; dose comes from the manifest")
    dataset = inside(args.dataset)
    out = inside(args.out)
    out.mkdir(parents=True, exist_ok=True)
    verify_dataset(dataset, partitions=("train", "validation"))
    if file_hash(dataset / "bundle.json") != frozen["dataset_bundle_file_sha256"]:
        raise ValueError("C4 dataset bundle differs from the frozen identity")
    for relative, expected in frozen["sha256"].items():
        if file_hash(inside(relative)) != expected:
            raise ValueError(f"C4 frozen input/code drift: {relative}")

    started, arms = time.time(), []
    print(f"[{time.strftime('%H:%M:%S')}] C4 ladder start: three serial arms, ~10 min each on an idle GPU",
          flush=True)
    for level in sorted(args.levels):
        manifest = inside(Path(args.manifest_dir) / f"dose_{level:03d}.json")
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        spec = TrainSpec(**{**recipe, "train_episode_manifest": str(manifest)})
        run = inside(f".runtime/training/c4_dose_{level:03d}_{args.suffix}")
        if run.exists():
            raise FileExistsError(run)
        with contextlib.redirect_stdout(io.StringIO()):
            report = train(run, dataset, spec)
        print(f"[{time.strftime('%H:%M:%S')}] dose {level}: training {report['status']} "
              f"at step {report['steps']}/{spec.updates}", flush=True)
        checkpoint = inside(report["checkpoint"])
        initial_checkpoint = inside(Path(report["checkpoint"]).parent / "step_000000")
        baseline = inside(f".runtime/evaluation/c4_dose_{level:03d}_baseline_{args.suffix}")
        home = inside(f".runtime/evaluation/c4_dose_{level:03d}_home_{args.suffix}")
        baseline_report = evaluate(baseline, initial_checkpoint, list(args.seeds),
                                   purpose="development_only", max_seconds=600)
        home_report = evaluate(home, checkpoint, list(args.seeds),
                               purpose="development_only", max_seconds=600)
        comparison = compare(baseline, home)
        write_json(out / f"PAIRED_HOME_dose_{level:03d}.json", comparison)
        print(f"[{time.strftime('%H:%M:%S')}] dose {level}: baseline home "
              f"{baseline_report['conditions']['home']['successes']}/{baseline_report['conditions']['home']['count']}"
              f", trained home {home_report['conditions']['home']['successes']}/{home_report['conditions']['home']['count']}"
              "; arm report written", flush=True)
        arm = {"dose_level": level, "episodes": manifest.name, "training_run": str(run),
               "training_steps": report["steps"], "complete": report["complete"],
               "initial_validation_l1": report["initial_validation_l1"],
               "final_validation_l1": report["final_validation_l1"],
               "budget_status": report["budget_status"], "overrun_seconds": report["overrun_seconds"],
               "active_total_seconds": report["active_total_seconds"], "model_digest": report["model_digest"],
               "checkpoint": str(checkpoint), "baseline_run": str(baseline),
               "home": comparison["contrasts"]["home"]}
        arms.append(arm)
        write_json(out / f"DOSE_{level:03d}.json", arm)
    summary = {"schema_version": "c4-dose-ladder-v1", "status": "complete", "dataset": str(dataset),
               "dataset_bundle_sha256": frozen["dataset_bundle_file_sha256"],
               "recipe": {k: recipe[k] for k in sorted(recipe)}, "home_seeds": list(args.seeds),
               "gate": GATE, "arms": arms,
               "ladder": {arm["dose_level"]: {"home_successes": arm["home"]["after"]["successes"],
                                              "final_validation_l1": arm["final_validation_l1"],
                                              "dx_amplitude_ratio": None} for arm in arms},
               "teacher_frame_note": "dx_amplitude_ratio/dx_normalized_error are filled per arm with "
                                     "scripts/diagnose_policy_20260923.py on the arm checkpoint",
               "wall_seconds": round(time.time() - started, 3),
               "interpretation": "Development-only nested-dose ladder on one queue, one optimiser "
                                 "seed and one recipe; it cannot separate dose from optimisation "
                                 "exposure and cannot confirm learning."}
    write_json(out / "DOSE_LADDER.json", summary)
    print(json.dumps({"status": summary["status"],
                      "arms": [{"dose": a["dose_level"], "home_successes": a["home"]["after"]["successes"],
                                "final_l1": round(a["final_validation_l1"], 4)} for a in arms],
                      "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()

