"""Record failure episodes for the DDIM-25 demo (GPU, launch-gated).

Writes MP4/webm-quality frame bundles for failed home/shift episodes plus a
FAILURES.json index, and flips the MANIFEST slot from PENDING to RECORDED.
Run only under a user launch authorization; uses the dev reset window, never
the registered evaluation window.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--condition", default="joint_y_m020",
                        help="a shifted condition where the 6pp macro loss lives")
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cap-hours", type=float, default=None)
    parser.add_argument("--user-note", default=None)
    args = parser.parse_args()
    from research.skill_recovery.ddim25_demo import record_failures
    record_failures(episodes=args.episodes, condition_id=args.condition,
                    run=Path(args.run), device=args.device,
                    cap_hours=args.cap_hours, user_note=args.user_note)


if __name__ == "__main__":
    main()
