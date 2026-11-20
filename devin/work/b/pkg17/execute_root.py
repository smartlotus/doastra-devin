#!/usr/bin/env python3
"""pkg17 one-command root executor (option A — sealed Colab protocol).

One command once credentials land:

  python3.11 devin/work/b/pkg17/execute_root.py --root 4

Required environment (provisioned per R0 option A):
  DOASTRA_DRIVE_OAUTH_BUNDLE   write-scope OAuth bundle
  DOASTRA_COLAB_ACCOUNT_TOKEN  colab_cli account token (token.json)
Environment written by this script:
  devin/evidence/b_runtime/root_0<N>/{GUARD_DISPATCH,WORKER_OPENED,
  ARCHIVE_ACCEPTANCE,RELEASE}.json via R0 vendoring — this script only
  emits receipts under devin/work/b/pkg17/executed/root_0<N>/ for R0
  to vendor (lane boundary: never writes devin/evidence/).

Sequence (same contract as roots 01-03):
  1. derive packet via prepare_conditional_pilot.packet_for()
     (requires RENDER_PROFILE_PACKET_001.json template)
  2. GUARD_DISPATCH -> lease claimed, kernel opened (WORKER_OPENED)
  3. worker executes 8 head-by-arm cells inside caps
     (stop-new-compute at active_seconds - closeout_seconds)
  4. tar outputs -> Drive upload -> full-byte sha256 readback
     (ARCHIVE_ACCEPTANCE: FULL_BYTE_SHA256_PASS)
  5. release endpoint -> RELEASE_CONFIRMED; paid lease <= 4320
  6. emit receipts + run produce-style audit + validate_root_audit.py

BLOCKED until credentials provisioned — exits 3 with the missing item.
"""

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
STAGED = HERE / "staged"


def missing_credentials():
    need = {"DOASTRA_DRIVE_OAUTH_BUNDLE": "drive write-scope OAuth bundle",
            "DOASTRA_COLAB_ACCOUNT_TOKEN": "colab_cli account token"}
    return {k: v for k, v in need.items() if not os.environ.get(k)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=int, required=True,
                        choices=range(4, 9))
    parser.add_argument("--check-only", action="store_true",
                        help="verify staging + credentials, do not run")
    args = parser.parse_args()

    stage_path = STAGED / f"ROOT_{args.root:02d}_STAGE.json"
    if not stage_path.exists():
        print(json.dumps({"status": "BLOCKED",
                          "missing": f"stage receipt {stage_path.name} "
                                     "(run stage_roots_04_08.py)"}))
        return 3
    stage = json.loads(stage_path.read_text())

    missing = missing_credentials()
    status = {"root": stage["root"]["id"], "stage_sha256": stage["stage_sha256"],
              "status": "READY" if not missing else "BLOCKED",
              "missing_credentials": missing}
    if missing or args.check_only:
        print(json.dumps(status))
        return 0 if not missing else 3

    # credential-present path: chain to the sealed operator stack.
    # prepare_conditional_pilot.start_root(index) drives the whole
    # dispatch -> worker -> archive -> acceptance -> release flow via
    # operate_native_prefix + the colab_cli account token; this lane
    # only records the emitted receipts afterwards.
    sys.path.insert(0, str(
        REPO_ROOT / "reports/ab_b/B02b/near_goal_intervention/colab"))
    import prepare_conditional_pilot as pilot  # noqa: E402
    pilot.start_root(args.root)  # writes receipts under .runtime
    print(json.dumps(dict(status="DISPATCHED", **status)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
