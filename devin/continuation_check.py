#!/usr/bin/env python3
"""Verify a Devin development lane against the checked-out commit and evidence."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
LANES = {
    "r0": ("a", "b", "act", "papers", "recovery", "s1", "shared"),
    "a": ("a",),
    "b": ("b", "recovery"),
    "act": ("act", "papers", "s1"),
}


def git(*args):
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False, timeout=10
    )
    return result.stdout.strip() if result.returncode == 0 else None


def check_lane(args):
    has_git = (ROOT / ".git").exists()
    head = git("rev-parse", "HEAD") if has_git else None
    branch = git("branch", "--show-current") if has_git else None
    assigned = f"codex/devin-{args.lane}"
    if args.expect_head and head != args.expect_head:
        raise ValueError("Checkout is not at the reviewed source revision")
    if branch and branch not in {"main", assigned}:
        raise ValueError(f"Current branch is {branch}; this lane uses {assigned}")
    if args.verify_evidence:
        for group in LANES[args.lane]:
            verified = subprocess.run(
                [sys.executable, "devin/evidence/verify.py", "--group", group],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            if verified.returncode != 0:
                detail = (verified.stderr or verified.stdout).strip()[-2000:]
                raise ValueError(f"Evidence verification failed for {group}: {detail}")
    return {
        "lane": args.lane,
        "branch": branch,
        "head": head,
        "topic_branch": assigned,
        "verified_evidence_groups": LANES[args.lane] if args.verify_evidence else (),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=LANES, required=True)
    parser.add_argument("--expect-head", help="Reviewed full HEAD SHA of this exact checkout")
    parser.add_argument("--verify-evidence", action="store_true")
    args = parser.parse_args()
    if args.expect_head and not re.fullmatch(r"[a-f0-9]{40}", args.expect_head):
        parser.error("--expect-head takes a lowercase 40-hex SHA")
    try:
        result = check_lane(args)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"Continuation check failed: {exc}\n")
    result["observed_at"] = datetime.now(timezone.utc).isoformat()
    result["runtime_authority"] = "READ_ONLY"
    result["live_worker_status"] = "NOT_QUERIED"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
