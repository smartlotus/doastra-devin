"""Offline regression for two R0 checkpoints and a competing Git claim."""

from datetime import datetime, timezone
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BRANCH = "codex/devin-r0"
REFSPEC = f"HEAD:refs/heads/{BRANCH}"


def git(path, *args, check=True):
    return subprocess.run(["git", "-C", str(path), *args], check=check,
                          capture_output=True, text=True, timeout=30)


def helper(path, *args):
    subprocess.run([sys.executable, "devin/r0_checkpoint.py", *args], cwd=path, check=True, timeout=20)


def cursor(path):
    return json.loads((path / "devin/work/r0/NEXT.json").read_bytes())


def configure(path):
    git(path, "config", "user.email", "fixture@example.invalid")
    git(path, "config", "user.name", "Devin offline regression")
    git(path, "config", "commit.gpgsign", "false")


def commit(path, message):
    git(path, "add", "--", "devin")
    git(path, "commit", "-m", message)
    return git(path, "rev-parse", "HEAD").stdout.strip()


class ScheduleTest(unittest.TestCase):
    def test_consecutive_checkpoints_and_stop(self):
        choose = runpy.run_path(str(ROOT / "devin/schedule_preflight.py"))["decide"]
        now = datetime(2026, 11, 20, 5, tzinfo=timezone.utc)
        gate = json.loads((ROOT / "devin/SCHEDULE_GATE.json").read_bytes()) | {"state": "disabled"}
        self.assertFalse(choose(gate, None, "", {}, now)[0]["run"])
        gate.update(state="enabled", generation=1, ticket="r0-pilot", max_rounds=2,
                    expires_at="2026-11-25T05:00:00Z")

        with tempfile.TemporaryDirectory(prefix=".r0-schedule-", dir=ROOT) as folder:
            temp = Path(folder)
            bare, first, rival, second = (temp / name for name in ("bare", "first", "rival", "second"))
            bare.mkdir()
            first.mkdir()
            git(bare, "init", "--bare")
            git(first, "init", "--initial-branch", BRANCH)
            configure(first)
            git(first, "remote", "add", "origin", str(bare))
            (first / "devin/work/r0").mkdir(parents=True)
            shutil.copyfile(ROOT / "devin/r0_checkpoint.py", first / "devin/r0_checkpoint.py")
            initial = cursor(ROOT) | {"state": "ready", "generation": 1, "ticket": "r0-pilot",
                                      "sequence": 1, "next_action": "first", "owner": ""}
            (first / "devin/work/r0/NEXT.json").write_text(json.dumps(initial), encoding="utf-8")
            first_head = commit(first, "Fixture ready")
            git(first, "push", "origin", REFSPEC)
            one, state = choose(gate, cursor(first), first_head, {}, now)
            self.assertEqual(one["items"][0]["expected_head"], first_head)
            self.assertEqual(one["items"][0]["sequence"], 1)
            self.assertFalse(choose(gate, cursor(first), first_head, state, now)[0]["run"])

            git(temp, "clone", "--branch", BRANCH, "--depth", "1", bare.as_uri(), str(rival))
            configure(rival)
            helper(first, "claim", "--owner", "first-session", "--expected-head", first_head)
            helper(rival, "claim", "--owner", "rival-session", "--expected-head", first_head)
            self.assertFalse(choose(gate, cursor(first), first_head, state, now)[0]["run"])
            commit(first, "First claim")
            commit(rival, "Rival claim")
            git(first, "push", "origin", REFSPEC)
            self.assertNotEqual(git(rival, "push", "origin", REFSPEC, check=False).returncode, 0)

            helper(first, "finish", "--owner", "first-session", "--next-action", "second")
            second_head = commit(first, "First finish and second ready")
            git(first, "push", "origin", REFSPEC)
            two, state = choose(gate, cursor(first), second_head, state, now)
            self.assertEqual(two["items"][0]["expected_head"], second_head)
            self.assertEqual(two["items"][0]["sequence"], 2)
            self.assertFalse(choose(gate, cursor(first), second_head, state, now)[0]["run"])
            self.assertFalse(choose(gate | {"max_rounds": 1}, cursor(first), second_head, {}, now)[0]["run"])

            git(temp, "clone", "--branch", BRANCH, "--depth", "1", bare.as_uri(), str(second))
            configure(second)
            helper(second, "claim", "--owner", "second-session", "--expected-head", second_head)
            commit(second, "Second claim")
            git(second, "push", "origin", REFSPEC)
            helper(second, "finish", "--owner", "second-session")
            end = commit(second, "Second finish at stop")
            git(second, "push", "origin", REFSPEC)
            self.assertFalse(choose(gate, cursor(second), end, state, now)[0]["run"])
            self.assertFalse(choose(gate, initial, first_head, {}, now.replace(day=27))[0]["run"])


if __name__ == "__main__":
    unittest.main()
