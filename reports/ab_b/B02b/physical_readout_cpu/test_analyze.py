"""A changed robot must not become fabricated block-motion evidence."""
import copy
import gzip
import json
from pathlib import Path
import importlib.util
import unittest

import analyze


def local(name):
    spec = importlib.util.spec_from_file_location("physical_fixture_"+name,Path(__file__).with_name(name+".py"))
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


worker = local("worker")
fixture = local("test_worker")


class AuditFixtures(unittest.TestCase):
    def test_separate_raw_body_recomputation_rejects_substituted_object_motion(self):
        records,mapping = fixture.PhysicalFixtures().data()
        mapping.update(jnt_bodyid=[9],jnt_type=[0],jnt_qposadr=[6])
        for record in records:
            record["qpos"] = [0.]*13
        body = gzip.compress("\n".join(json.dumps(r) for r in records).encode())
        raw = gzip.decompress(body)
        pin = dict(file="fixture.gz",compressed=worker.proof(body),raw_bytes=len(raw),raw_sha256=worker.proof(raw)["sha256"])
        original = dict(observer=pin,controls=12,status="PREFIX_LIMIT",physical_root_sha256="3"*64,
            steps=[dict(kind="control",integration_sha256="1"*64) for _ in range(12)])
        row = dict(id="CPU_FIXTURE_ONLY",original_policy_status="PREFIX_LIMIT",physical_root_sha256="3"*64,
                   **worker.motion(records,mapping))
        result = analyze.verify_branch(row,original,{"fixture.gz":body},mapping)
        self.assertEqual(result["block_max_translation_mm"],0.)
        self.assertAlmostEqual(result["jaw_max_translation_mm"],12.)
        row["body_motion"]["9"]["max_translation_from_reset_mm"] = 12.
        with self.assertRaisesRegex(ValueError,"per-body"):
            analyze.verify_branch(row,original,{"fixture.gz":body},mapping)


if __name__ == "__main__":
    unittest.main()
