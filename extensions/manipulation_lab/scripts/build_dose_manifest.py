"""Build nested training-dose manifests from the train partition of a frozen dataset."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from manipulation_lab.dataset import create_dose_manifest, verify_dataset  # noqa: E402
from manipulation_lab.storage import inside, read_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--levels", nargs="+", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    dataset = inside(args.dataset)
    bundle = read_json(dataset / "bundle.json")["payload"]
    train_members = list(bundle["splits"]["train"])
    validation = set(bundle["splits"]["validation"])
    test = set(bundle["splits"]["test"])
    if set(train_members) & (validation | test):
        raise ValueError("Train partition overlaps validation/test")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for level in sorted(args.levels):
        if not 1 <= level <= len(train_members):
            raise ValueError(f"Dose level {level} outside 1..{len(train_members)}")
        chosen = train_members[:level]
        path = out_dir / f"dose_{level:03d}.json"
        payload, digest = create_dose_manifest(dataset, chosen, dose_level=level, out=path)
        verify_dataset(dataset, partitions=("train",))
        records.append({"dose_level": level, "episode_count": payload["episode_count"],
                        "frames": sum(row["frames"] for row in payload["episodes"].values()),
                        "manifest": str(path), "sha256": digest})
    print(json.dumps({"schema_version": "c4-dose-manifest-set-v1", "dataset": str(dataset),
                      "dataset_bundle_sha256": read_json(dataset / "bundle.json")["sha256"],
                      "train_partition_size": len(train_members),
                      "selection_rule": "frozen prefix of the bundle train order; nested",
                      "manifests": records}, indent=2))


if __name__ == "__main__":
    main()
