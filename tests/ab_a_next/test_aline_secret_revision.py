"""Keep a credential repair separate from every frozen process and run identity."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/ab_a_next"))
import operate_live_stop_aline as revision
from operate_live_stop_aline import SECRET_NAME, revised_notebook


class SecretRevisionTests(unittest.TestCase):
    def test_only_top_level_credential_lookup_changes(self):
        plan = ROOT / "plans/20261112_ab_a_next/live_stop_rehearsal_001"
        binding = json.loads((plan / "BINDING.json").read_bytes())
        original = (plan / "notebook.ipynb").read_bytes()
        self.assertEqual(hashlib.sha256(original).hexdigest(), binding["notebook_sha256"])
        before = json.loads(original)
        after = json.loads(revised_notebook(original))
        code = "".join(after["cells"][0]["source"])
        expected = ("    from kaggle_secrets import UserSecretsClient\n"
                    f"    drive = DriveSession(json.loads(UserSecretsClient().get_secret({SECRET_NAME!r})))")
        self.assertEqual(code.count(expected), 1)
        restored = code.replace(expected, "    drive = DriveSession(load_secret())")
        after["cells"][0]["source"] = restored.splitlines(keepends=True)
        self.assertEqual(before, after)
        self.assertIn(binding["run_id"], code)
        self.assertIn(binding["archive_id"], code)
        with self.assertRaises(ValueError):
            revised_notebook(revised_notebook(original))

    def test_exact_version_profile_preserves_shared_run_and_rejects_other_versions(self):
        core = revision.core
        with tempfile.TemporaryDirectory(dir=ROOT / ".ops/local") as directory:
            with patch.object(core.audit, "FOLDER", Path(directory)), \
                    patch.object(core, "PLAN"), patch.object(core, "EXACT_VERSION"), \
                    patch.object(core, "RECOVERY_VERSION"), patch.object(core, "attempt_folder"):
                for version in (6, 7):
                    revision.configure(version)
                    self.assertEqual(core.EXACT_VERSION, version)
                    self.assertEqual(core.RECOVERY_VERSION, -1)
                    self.assertEqual(core.PLAN, revision.REVISION_PLAN)
                    self.assertEqual(core.attempt_folder(version), Path(directory) / f"saved_v{version}")
                    with self.assertRaises(ValueError):
                        core.attempt_folder(version + 1)
                with self.assertRaises(ValueError):
                    revision.configure(8)


if __name__ == "__main__":
    unittest.main()
