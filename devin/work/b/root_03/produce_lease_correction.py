#!/usr/bin/env python3
"""Re-derive root_03's lease correction from the original receipts.

paid_lease_seconds   = WORKER_OPENED.processing_stop_epoch
                       - GUARD_DISPATCH.epoch              (lease cap 4320)
active_worker_seconds = ARCHIVE.tar TERMINAL.elapsed_seconds (active cap 4080)

Every number is recomputed from the vendored receipts themselves (or the
git ref via --ref); no values are transcribed from the produced audit.
Emits devin/work/b/root_03/LEASE_CORRECTION.json; exit 0 when both caps
hold and the produced audit's values agree with the receipts.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
B = "devin/evidence/b_runtime/root_03"
DISPATCH = f"{B}/guard/GUARD_DISPATCH.json"
OPENED = f"{B}/WORKER_OPENED.json"
ARCHIVE = f"{B}/ARCHIVE.tar"
AUDIT = HERE / "INDEPENDENT_AUDIT.json"
LEASE_CAP_S = 4320
ACTIVE_CAP_S = 4080


def git_blob(ref, path):
    return subprocess.run(["git", "-C", str(REPO_ROOT), "show",
                           f"{ref}:{path}"], capture_output=True,
                          check=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default=None,
                        help="git ref for receipts (default: worktree, "
                             "falling back to origin/codex/devin-r0)")
    args = parser.parse_args()

    def blob(path):
        if args.ref:
            return git_blob(args.ref, path)
        p = REPO_ROOT / path
        if p.exists():
            return p.read_bytes()
        return git_blob("origin/codex/devin-r0", path)

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    dispatch_raw, opened_raw, archive_raw = (
        blob(DISPATCH), blob(OPENED), blob(ARCHIVE))
    dispatch = json.loads(dispatch_raw)
    opened = json.loads(opened_raw)
    with tarfile.open(fileobj=io.BytesIO(archive_raw)) as tar:
        terminal = json.loads(tar.extractfile("TERMINAL.json").read())

    paid = opened["processing_stop_epoch"] - dispatch["epoch"]
    active = terminal["elapsed_seconds"]
    audit = json.loads(AUDIT.read_text())

    report = {
        "schema": "b-root03-lease-correction-v1",
        "root": "feasibility-003 (root_03)",
        "receipts": {
            "guard_dispatch": {"path": DISPATCH,
                               "sha256": sha(dispatch_raw),
                               "epoch": dispatch["epoch"]},
            "worker_opened": {"path": OPENED,
                              "sha256": sha(opened_raw),
                              "processing_stop_epoch":
                              opened["processing_stop_epoch"]},
            "archive_terminal": {"path": f"{ARCHIVE}#TERMINAL.json",
                                 "sha256": sha(archive_raw),
                                 "elapsed_seconds": active},
        },
        "derived": {
            "paid_lease_seconds": paid,
            "active_worker_seconds": active,
            "formula": "processing_stop_epoch - guard_dispatch_epoch",
        },
        "caps": {"lease_seconds": LEASE_CAP_S,
                 "active_seconds": ACTIVE_CAP_S},
        "bounds": {
            "paid_lease_within_cap": paid <= LEASE_CAP_S,
            "active_within_cap": active <= ACTIVE_CAP_S,
        },
        "audit_agreement": {
            "paid_lease_seconds_match":
            paid == audit["paid_lease_seconds"],
            "active_worker_seconds_match":
            active == audit["active_worker_seconds"],
            "audit_time_caps_pass": audit["time_caps_pass"],
        },
    }
    report["correction_required"] = not (
        report["audit_agreement"]["paid_lease_seconds_match"]
        and report["audit_agreement"]["active_worker_seconds_match"])
    report["pass"] = (all(report["bounds"].values())
                      and not report["correction_required"])
    out = json.dumps(report, indent=1, sort_keys=True) + "\n"
    (HERE / "LEASE_CORRECTION.json").write_text(out)
    print(json.dumps({"pass": report["pass"], "paid": paid,
                      "active": active}))
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
