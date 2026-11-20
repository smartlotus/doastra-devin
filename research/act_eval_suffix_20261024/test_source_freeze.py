import json
import tempfile
import unittest
from pathlib import Path

from .source_freeze import ARTIFACT, OLD_BINDING, SOURCE_PATHS, reconcile, verify


class SourceFreezeTests(unittest.TestCase):
    def test_manifest_is_current_and_explicitly_non_admitting(self):
        manifest = json.loads(ARTIFACT.read_text(encoding="utf-8"))
        result = verify(manifest)
        self.assertEqual(result["files"], len(SOURCE_PATHS))
        self.assertFalse(result["cloud_admission"])
        self.assertTrue(manifest["old_binding_immutable"])

    def test_reconciliation_records_old_hash_drift_without_mutating_old_binding(self):
        before = OLD_BINDING.read_bytes()
        manifest = reconcile()
        self.assertGreater(len(manifest["drift"]), 0)
        self.assertFalse(manifest["cloud_admission"])
        self.assertEqual(before, OLD_BINDING.read_bytes())

    def test_current_source_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in SOURCE_PATHS:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((Path(__file__).resolve().parents[2] / relative).read_bytes())
            manifest = reconcile(root=root, old_binding=OLD_BINDING)
            changed = root / SOURCE_PATHS[0]
            changed.write_bytes(changed.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Current suffix source hash drift"):
                verify(manifest, root=root)


if __name__ == "__main__":
    unittest.main()
