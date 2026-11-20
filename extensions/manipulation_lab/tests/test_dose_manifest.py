"""Dose-manifest contract tests: nesting, leakage refusals, write-once, tamper detection."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from manipulation_lab.dataset import (DOSE_MANIFEST_SCHEMA, create_dose_manifest,
                                      verify_dataset, verify_dose_manifest)
from manipulation_lab.learning import TrainSpec
from manipulation_lab.storage import ROOT, read_json

DATASET = ROOT / "datasets/learning_dev16_v1"


class DoseManifestTests(unittest.TestCase):
    def setUp(self):
        self.bundle = verify_dataset(DATASET)
        self.train = list(self.bundle["splits"]["train"])
        base = ROOT / ".runtime/tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.tmp = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def manifest(self, ids, level, name="dose.json"):
        path = self.tmp / name
        payload, digest = create_dose_manifest(DATASET, ids, dose_level=level, out=path)
        return path, payload, digest

    def test_nested_prefix_is_accepted_and_verified(self):
        ids = self.train[:4]
        path, payload, digest = self.manifest(ids, 4)
        self.assertEqual(payload["schema_version"], DOSE_MANIFEST_SCHEMA)
        self.assertEqual(payload["episode_count"], 4)
        self.assertEqual(payload["train_partition_size"], len(self.train))
        checked, checked_hash = verify_dose_manifest(path, DATASET, self.bundle)
        self.assertEqual(checked["episode_ids"], ids)
        self.assertEqual(checked_hash, digest)

    def test_validation_or_test_members_are_refused(self):
        outsider = self.bundle["splits"]["validation"][0]
        with self.assertRaisesRegex(ValueError, "original train members"):
            self.manifest([*self.train[:2], outsider], 3, "leak.json")

    def test_duplicate_or_empty_ids_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.manifest([self.train[0], self.train[0]], 2, "dup.json")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.manifest([], 0, "empty.json")

    def test_manifest_is_write_once(self):
        self.manifest(self.train[:2], 2, "once.json")
        with self.assertRaises(FileExistsError):
            self.manifest(self.train[:3], 3, "once.json")

    def test_tampered_manifest_is_refused(self):
        path, _, _ = self.manifest(self.train[:3], 3, "tamper.json")
        record = read_json(path)
        record["episodes"][record["episode_ids"][0]]["frames"] += 1
        path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "drift"):
            verify_dose_manifest(path, DATASET, self.bundle)

    def test_manifest_bound_to_another_dataset_is_refused(self):
        path, _, _ = self.manifest(self.train[:2], 2, "other.json")
        with patch("manipulation_lab.dataset.file_hash", return_value="0" * 64):
            with self.assertRaisesRegex(ValueError, "another dataset bundle"):
                verify_dose_manifest(path, DATASET, self.bundle)

    def test_spec_rejects_dose_manifest_for_research_purpose(self):
        with self.assertRaisesRegex(ValueError, "development_only"):
            TrainSpec(purpose="research", train_episode_manifest=str(self.tmp / "dose.json"))

    def test_train_spec_accepts_dose_manifest_for_development(self):
        spec = TrainSpec(train_episode_manifest="dose_004.json")
        self.assertEqual(spec.train_episode_manifest, "dose_004.json")
        self.assertIsNone(spec.task_reference)
