"""Offline regression for copy-on-start workspace re-entry surfacing.

A session booting from a snapshot copy must see, without any provider call:
the lane branch already owned by another session's commits, a checkout behind
remote main, and a stale evidence inventory.
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "devin/reentry_check.py"
BRANCH = "codex/devin-r0"
INV = "devin/evidence/INVENTORY.json"


def git(path, *args, check=True):
    return subprocess.run(["git", "-C", str(path), *args], check=check,
                          capture_output=True, text=True, timeout=30)


def configure(path):
    git(path, "config", "user.email", "fixture@example.invalid")
    git(path, "config", "user.name", "Devin reentry regression")
    git(path, "config", "commit.gpgsign", "false")


def commit_all(path, message):
    git(path, "add", "-A")
    git(path, "commit", "-m", message)
    return git(path, "rev-parse", "HEAD").stdout.strip()


def seed_checkout(path):
    """Minimal portable-evidence fixture: one inventoried evidence file."""
    evidence = path / "devin/evidence"
    evidence.mkdir(parents=True)
    payload = b"compact evidence bytes\n"
    import hashlib
    (evidence / "artifact.bin").write_bytes(payload)
    inventory = {
        "schema": "doastra-devin-evidence-v1",
        "files": [{"path": "devin/evidence/artifact.bin", "group": "shared",
                   "bytes": len(payload),
                   "sha256": hashlib.sha256(payload).hexdigest()}],
        "group_bytes": {"shared": len(payload)},
    }
    (evidence / "INVENTORY.json").write_text(json.dumps(inventory), encoding="utf-8")


def reentry(path, *extra):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--lane", "r0", "--root", str(path), *extra],
        capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


class ReentryTest(unittest.TestCase):
    def test_stale_copy_surfaces_lane_owner_checkout_and_evidence(self):
        with tempfile.TemporaryDirectory(prefix=".r0-reentry-", dir=ROOT) as folder:
            temp = Path(folder)
            bare, writer, copy = (temp / name for name in ("bare", "writer", "copy"))
            git(temp, "init", "--bare", str(bare))
            git(temp, "init", "--initial-branch", "main", str(writer))
            configure(writer)
            git(writer, "remote", "add", "origin", str(bare))
            seed_checkout(writer)
            base = commit_all(writer, "Reviewed transfer base")
            git(writer, "push", "origin", "HEAD:refs/heads/main")

            git(temp, "clone", "--branch", "main", bare.as_uri(), str(copy))
            configure(copy)

            git(writer, "switch", "-c", BRANCH)
            (writer / "devin/work/r0").mkdir(parents=True)
            (writer / "devin/work/r0/HANDOFF.md").write_text("lane checkpoint\n", encoding="utf-8")
            lane_head = commit_all(writer, "R0 lane checkpoint")
            git(writer, "push", "origin", f"HEAD:refs/heads/{BRANCH}")
            git(writer, "switch", "main")
            inventory = json.loads((writer / INV).read_bytes())
            inventory["files"].append({"path": "devin/evidence/new.bin", "group": "shared",
                                       "bytes": 1, "sha256": "0" * 64})
            (writer / INV).write_text(json.dumps(inventory), encoding="utf-8")
            git(writer, "commit", "-am", "Advance evidence inventory on main")
            git(writer, "push", "origin", "HEAD:refs/heads/main")

            report = reentry(copy)
            self.assertEqual(report["head"], base)
            self.assertFalse(report["provider_contacted"])
            self.assertEqual(report["remote_lane_branch"]["head"], lane_head)
            self.assertEqual(report["remote_lane_branch"]["relation"], "behind")
            self.assertEqual(report["remote_main"]["relation"], "behind")
            self.assertNotEqual(report["evidence_inventory"]["local_blob"],
                                report["evidence_inventory"]["remote_blob"])
            self.assertEqual(set(report["issues"]),
                             {"DUPLICATE_LANE_WRITER", "STALE_CHECKOUT", "STALE_EVIDENCE_INVENTORY"})
            self.assertEqual(report["reentry"], "review-required")

    def test_current_copy_and_owned_lane_tip_are_clear(self):
        with tempfile.TemporaryDirectory(prefix=".r0-reentry-", dir=ROOT) as folder:
            temp = Path(folder)
            bare, writer = temp / "bare", temp / "writer"
            git(temp, "init", "--bare", str(bare))
            git(temp, "init", "--initial-branch", "main", str(writer))
            configure(writer)
            git(writer, "remote", "add", "origin", str(bare))
            seed_checkout(writer)
            commit_all(writer, "Reviewed transfer base")
            git(writer, "push", "origin", "HEAD:refs/heads/main")
            git(writer, "switch", "-c", BRANCH)
            (writer / "devin/work/r0").mkdir(parents=True)
            (writer / "devin/work/r0/HANDOFF.md").write_text("lane checkpoint\n", encoding="utf-8")
            commit_all(writer, "R0 lane checkpoint")
            git(writer, "push", "origin", f"HEAD:refs/heads/{BRANCH}")

            report = reentry(writer)
            self.assertEqual(report["issues"], [])
            self.assertEqual(report["reentry"], "clear")
            self.assertEqual(report["remote_lane_branch"]["relation"], "identical")

            copy = temp / "copy"
            git(temp, "clone", "--branch", "main", bare.as_uri(), str(copy))
            report = reentry(copy, "--no-fetch")
            self.assertEqual(report["remote_main"]["relation"], "identical")
            self.assertIn("DUPLICATE_LANE_WRITER", report["issues"])


if __name__ == "__main__":
    unittest.main()
