"""Build a train-only motion-candidate manifest without reading validation/test samples."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manipulation_lab.dataset import create_sampling_subset_manifest, write_sampling_subset_manifest
from manipulation_lab.storage import inside


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="datasets/cube_place_cohort_a")
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--window", type=int, default=4)
    args = parser.parse_args(argv)
    payload = create_sampling_subset_manifest(
        args.dataset, [args.episode_id], movement_threshold=args.threshold, movement_window=args.window)
    payload["status"] = "prepared_not_run"
    output = inside(args.out)
    output_hash = write_sampling_subset_manifest(output, payload)
    summary = payload["episodes"][args.episode_id]
    print(json.dumps({"status": payload["status"], "output": str(output), "sha256": output_hash, "episode_id": args.episode_id,
        "seed": summary["seed"], "frames": summary["frames"],
        "moving_dx": summary["moving_frame_count_dx"], "moving_dy": summary["moving_frame_count_dy"],
        "candidate_starts": summary["candidate_start_count"],
        "candidate_starts_sha256": payload["candidate_starts_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
