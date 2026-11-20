"""Update the R0 development cursor in a local checkout. Publish it by fast-forward push."""

import argparse
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parent.parent
CURSOR = ROOT / "devin/work/r0/NEXT.json"


def transition(cursor, command, owner, next_action):
    if command == "claim":
        if cursor["state"] != "ready" or cursor["owner"]:
            raise ValueError("The checkpoint is not available for a new owner")
        return cursor | {"state": "active", "owner": owner}
    if cursor["state"] != "active" or cursor["owner"] != owner:
        raise ValueError("Only the currently recorded R0 owner can finish this checkpoint")
    if next_action:
        return cursor | {"state": "ready", "sequence": cursor["sequence"] + 1,
                         "owner": "", "next_action": next_action}
    return cursor | {"state": "stopped", "owner": "", "next_action": ""}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, timeout=10).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("claim", "finish"))
    parser.add_argument("--owner", required=True, help="Unique Devin session ID")
    parser.add_argument("--expected-head", help="Exact preflight commit, required for claim")
    parser.add_argument("--next-action", default="", help="One already-authorized successor; omit to stop")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{2,100}", args.owner):
        parser.error("Use an exact session ID without a URL or credential")
    if args.command == "claim" and not re.fullmatch(r"[a-f0-9]{40}", args.expected_head or ""):
        parser.error("claim requires the exact preflight SHA")
    try:
        if git("branch", "--show-current") != "codex/devin-r0":
            raise ValueError("Use the dedicated codex/devin-r0 branch")
        if args.command == "claim" and (git("rev-parse", "HEAD") != args.expected_head or git("status", "--porcelain")):
            raise ValueError("Claim requires a clean checkout at the exact preflight commit")
        if CURSOR.is_symlink() or not CURSOR.is_file():
            raise ValueError("R0 cursor file is missing or unsafe")
        cursor = json.loads(CURSOR.read_bytes())
        if cursor["schema"] != "doastra-devin-r0-checkpoint-v1":
            raise ValueError("Unexpected R0 cursor schema")
        updated = transition(cursor, args.command, args.owner, args.next_action.strip())
        pending = CURSOR.with_suffix(".tmp")
        pending.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
        pending.replace(CURSOR)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"R0 cursor refused: {exc}\n")


if __name__ == "__main__":
    main()
