import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import artifacts as a


class ArtifactsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="test_tmp_")
        self.base = Path(self.tmp.name)
        self.root = self.base / "run"
        self.root.mkdir()
        (self.root / "logs.json").write_text('{"result":"not scientific evidence"}')
        (self.root / "scores.csv").write_text("episode_id,status\ne1,NOT_RUN\n")
        self.budget = dict(max_file_bytes=16384, max_total_bytes=32768, max_archive_bytes=65536, min_free_bytes=a.FLOOR)
        self.request = dict(run_id="TEST_ONLY", paths=["logs.json", "scores.csv"], budgets=self.budget)
        self.archive, self.manifest = self.base / "output.zip", self.base / "manifest.json"

    def tearDown(self):
        self.tmp.cleanup()

    def export(self):
        return a.export(self.root, self.request, self.archive, self.manifest)

    def rewrite(self, entries):
        target = self.base / "modified.zip"
        with zipfile.ZipFile(target, "w") as z:
            for key, value in entries:
                z.writestr(key, value)
        return target

    def test_roundtrip_and_sources_preserved(self):
        result = self.export()
        expected = a.read_json(self.manifest)
        self.assertEqual(result, a.verify(self.archive, expected, self.budget))
        self.assertEqual(result["files"], 2)
        self.assertEqual(result["provider_durability"], "NOT_VERIFIED")
        self.assertTrue((self.root / "logs.json").exists())

    def test_exclusive_outputs(self):
        self.export()
        old = self.archive.read_bytes()
        with self.assertRaises(ValueError):
            self.export()
        self.assertEqual(old, self.archive.read_bytes())

    def test_paths_and_credentials(self):
        for name in ("../x", "/x", "a//x", "a/./x", "C:/x", "a\\x", ".private/x", "access/log.json", ".env", "token.json", "x.zip", "x.tar.gz", "NUL.txt", "a./x"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                a.safe_name(name)

    def test_duplicate_and_missing_allowlist(self):
        for names in (["logs.json", "LOGS.JSON"], ["missing.json"], []):
            self.request["paths"] = names
            with self.assertRaises((ValueError, FileNotFoundError)):
                self.export()

    def test_size_and_disk_bounds(self):
        self.request["budgets"]["max_file_bytes"] = 2
        with self.assertRaises(ValueError):
            self.export()
        self.request["budgets"]["max_file_bytes"] = 16384
        with patch.object(a.shutil, "disk_usage", return_value=shutil._ntuple_diskusage(10**10, 10**10-a.FLOOR, a.FLOOR)):
            with self.assertRaisesRegex(ValueError, "disk floor"):
                self.export()
        self.assertFalse(self.archive.exists())
        self.request["budgets"]["min_free_bytes"] = 1
        with self.assertRaisesRegex(ValueError, "3 GiB"):
            self.export()

    def test_archive_budget(self):
        self.request["budgets"]["max_archive_bytes"] = 1
        with self.assertRaisesRegex(ValueError, "archive budget"):
            self.export()

    def test_omission_extra_tamper_truncation(self):
        self.export()
        expected = a.read_json(self.manifest)
        with zipfile.ZipFile(self.archive) as z:
            entries = [(i.filename, z.read(i.filename)) for i in z.infolist()]
        for changed in (entries[:-1], entries + [("extra.txt", b"x")], [(k, b"z" * len(v) if k == "logs.json" else v) for k, v in entries]):
            target = self.rewrite(changed)
            with self.assertRaises(ValueError):
                a.verify(target, expected, self.budget)
        target = self.base / "truncated.zip"
        target.write_bytes(self.archive.read_bytes()[:-30])
        with self.assertRaises(zipfile.BadZipFile):
            a.verify(target, expected, self.budget)

    def test_external_manifest_required(self):
        self.export()
        expected = a.read_json(self.manifest)
        expected["run_id"] = "wrong-run"
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            a.verify(self.archive, expected, self.budget)

    def test_stream_bound(self):
        with self.assertRaises(ValueError):
            a.digest_stream(io.BytesIO(b"123"), 2)

    def test_symlink_rejection(self):
        # Portable simulated lstat is required on Windows without symlink privilege.
        real = Path.lstat
        class FakeStat:
            st_mode = 0o120777
            st_file_attributes = 0
        with patch.object(Path, "lstat", lambda p: FakeStat() if p == self.root / "logs.json" else real(p)):
            with self.assertRaisesRegex(ValueError, "symlink"):
                self.export()

    def test_episode_denominators_and_ids(self):
        records = {"expected_episode_ids": [f"00{i+1}" for i in range(len(a.STATUSES))], "episodes": [{"episode_id": f"00{i+1}", "status": s, "success": s == "VALID_SUCCESS"} for i, s in enumerate(a.STATUSES)]}
        result = a.summarize(records)
        self.assertEqual(result["counts"], dict.fromkeys(a.STATUSES, 1))
        self.assertEqual(result["episode_ids"], records["expected_episode_ids"])
        self.assertEqual(result["success_fraction_of_task_completed"], .5)
        self.assertEqual(result["task_expected"], 7)
        self.assertEqual(result["qualification_records"], 1)
        self.assertEqual(result["task_unresolved_or_invalid"], 5)
        self.assertEqual(result["successes_over_task_expected"], 1/7)
        for bad in (records["episodes"][:-1], records["episodes"] + [records["episodes"][0]]):
            with self.assertRaises(ValueError):
                a.summarize(dict(records, episodes=bad))
        self.assertIsNone(a.summarize({"expected_episode_ids": [], "episodes": []})["success_fraction_of_task_completed"])

    def test_native_status_semantics(self):
        def payload(row):
            return {"expected_episode_ids": ["native-001"], "episodes": [dict(episode_id="native-001", **row)]}
        for row in ({"status": "VALID_SUCCESS", "success": False}, {"status": "VALID_FAILURE"}, {"status": "SUCCESS", "success": True}, {"status": "TASK_FAILURE", "success": False}):
            with self.assertRaises(ValueError):
                a.summarize(payload(row))
        result = a.summarize(payload({"status": "VALID_FAILURE", "success": False, "qualification": True, "reason": "ENVELOPE_REFUSAL"}))
        self.assertEqual(result["counts"]["VALID_FAILURE"], 1)
        self.assertEqual(result["task_completed"], 0)
        self.assertEqual(result["task_expected"], 0)
        self.assertEqual(result["episodes"][0]["reason"], "ENVELOPE_REFUSAL")
        self.assertIsNone(result["success_fraction_of_task_completed"])

    def test_source_mutation_rejected(self):
        original = a.source_path
        calls = 0
        def mutate(root, name):
            nonlocal calls
            calls += 1
            if calls == 3:
                (self.root / "logs.json").write_text("changed")
            return original(root, name)
        with patch.object(a, "source_path", mutate):
            with self.assertRaisesRegex(ValueError, "source changed"):
                self.export()
        self.assertFalse(self.manifest.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
