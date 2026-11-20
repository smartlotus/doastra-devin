#!/usr/bin/env python3
"""Check whether a copy-on-start checkout may resume a lane without conflicts.

A new Devin session boots a snapshot copy of this repository. That copy can be
older than the remote: another session may already own the lane branch, and
the checkout's code and evidence may be stale. This check surfaces those
states read-only. It never contacts a compute/storage provider: the only
network operation is an optional ``git fetch`` of ``main`` and the lane's
topic branch, skipped with ``--no-fetch``.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
LANES = {"r0", "a", "b", "act"}
INVENTORY = "devin/evidence/INVENTORY.json"


def git(root, *args, check=True):
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True,
        check=False, timeout=30
    )
    if check and result.returncode != 0:
        raise ValueError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip() if result.returncode == 0 else None


def relation(root, head, remote):
    """Describe local head against a remote ref: identical/ahead/behind/diverged."""
    if remote is None:
        return "absent"
    if head == remote:
        return "identical"
    base = git(root, "merge-base", head, remote)
    if base == head:
        return "behind"
    if base == remote:
        return "ahead"
    return "diverged"


def blob(root, ref, path):
    return git(root, "rev-parse", f"{ref}:{path}", check=False)


def reentry(root, lane, fetch):
    lane_branch = f"codex/devin-{lane}"
    head = git(root, "rev-parse", "HEAD")
    issues = []
    report = {
        "lane": lane,
        "lane_branch": lane_branch,
        "head": head,
        "root": str(root),
        "provider_contacted": False,
    }
    if fetch:
        fetched = git(root, "fetch", "--quiet", "--no-tags", "origin",
                      "main", lane_branch, check=False)
        report["fetch"] = "ok" if fetched is not None else "unavailable"
        if fetched is None:
            issues.append("REMOTE_LOOKUP_FAILED")
    remote_main = git(root, "rev-parse", "origin/main", check=False)
    remote_lane = git(root, "rev-parse", f"origin/{lane_branch}", check=False)
    report["remote_main"] = {"head": remote_main,
                             "relation": relation(root, head, remote_main)}
    report["remote_lane_branch"] = {"head": remote_lane,
                                    "relation": relation(root, head, remote_lane)}
    lane_rel = report["remote_lane_branch"]["relation"]
    if lane_rel in {"behind", "diverged"}:
        issues.append("DUPLICATE_LANE_WRITER")
    elif lane_rel == "ahead":
        issues.append("UNPUBLISHED_LANE_COMMITS")
    if remote_main is not None and relation(root, head, remote_main) == "behind":
        issues.append("STALE_CHECKOUT")
    local_inv = blob(root, "HEAD", INVENTORY)
    remote_inv = blob(root, remote_main, INVENTORY) if remote_main else None
    report["evidence_inventory"] = {
        "path": INVENTORY,
        "local_blob": local_inv,
        "remote_blob": remote_inv,
    }
    if remote_inv is not None and local_inv != remote_inv:
        issues.append("STALE_EVIDENCE_INVENTORY")
    report["issues"] = issues
    report["reentry"] = "clear" if not issues else "review-required"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=sorted(LANES), required=True)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="Checkout root to inspect (default: this repository)")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Use cached remote refs without fetching")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if not (root / ".git").exists():
            raise ValueError(f"{root} is not a Git checkout")
        print(json.dumps(reentry(root, args.lane, not args.no_fetch), indent=2))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"Re-entry check failed: {exc}\n")


if __name__ == "__main__":
    main()
