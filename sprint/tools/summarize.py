"""Write the standard summary of a package's rollout rows (lanes run this before delivering).

    python3 -B sprint/tools/summarize.py --lane pub --package P3

Reads sprint/lanes/<lane>/rows/<package>.*.jsonl.gz and writes
sprint/lanes/<lane>/reports/<package>.summary.json. The acceptance tool recomputes the same
summary and requires the two to be equal.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sprint.lib import goalmetrics as gm  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lane", required=True)
    parser.add_argument("--package", required=True)
    args = parser.parse_args()
    lane = ROOT / "sprint/lanes" / args.lane
    files = sorted(lane.glob(f"rows/{args.package}.*.jsonl.gz"))
    if not files:
        raise SystemExit(f"no rows/{args.package}.*.jsonl.gz under {lane}")
    rows = []
    for file in files:
        rows += [json.loads(line) for line in gzip.decompress(file.read_bytes()).splitlines() if line.strip()]
    bad = [(i, e) for i, e in ((i, gm.row_errors(r)) for i, r in enumerate(rows)) if e]
    if bad:
        raise SystemExit(f"{len(bad)} rows fail the schema, first: {bad[0]}")
    pairing = gm.pairing_errors(rows)
    if pairing:
        raise SystemExit(f"pairing errors: {pairing[:3]}")
    out = lane / "reports" / f"{args.package}.summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(gm.standard_summary(rows), ensure_ascii=False, indent=1) + "\n")
    print(f"{len(rows)} rows from {len(files)} files -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
