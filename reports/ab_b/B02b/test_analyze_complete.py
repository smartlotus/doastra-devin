"""Regression fixtures for source-code and cross-contract identity checks."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from analyze_complete import verify_embedded_sources, verify_successor
from analyze_formal import proof


class CompleteAuditTests(unittest.TestCase):
    def test_embedded_source_distinguishes_hash_metadata_and_rejects_tamper(self):
        sources = {"module.py": "def policy():\n    return 1\n"}
        pins = {name: sha256(body.encode()).hexdigest() for name, body in sources.items()}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            def save(code):
                (folder / "notebook.ipynb").write_text(json.dumps(dict(cells=[dict(cell_type="code", source=[code])])) )
            save(f"metadata = {pins!r}\nsources = {sources!r}")
            self.assertEqual(verify_embedded_sources(folder, dict(sources_sha256=pins)), pins)
            save(f"metadata = {pins!r}\nsources = {{'module.py': 'return 2'}}")
            with self.assertRaises(ValueError):
                verify_embedded_sources(folder, dict(sources_sha256=pins))

    def test_successor_keeps_science_and_only_reduces_lease(self):
        stages = [dict(id=i, endpoint_ids=[f"e{i}"], active_seconds=4700, lease_seconds=4760,
                       cloud_ref=f"original-{i}") for i in (1, 2, 3)]
        stages[2]["endpoint_ids"] = ["fte256_v-s2"]
        old = dict(contract_id="old", shards=stages, training=dict(updates=1000), sources_sha256={"a": "hash"})
        body = json.dumps(old).encode()
        def successor():
            new = deepcopy(old)
            new.update(cloud_ref="final", successor_of=dict(contract_id="old", contract=proof(body)))
            new["shards"][2].update(active_seconds=4100, lease_seconds=4200, cloud_ref="final")
            return new
        def seal(new):
            new["contract_id"] = sha256(json.dumps({k:v for k,v in new.items() if k != "contract_id"},
                                                  sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            return new
        verify_successor(old, seal(successor()), body)
        changed = successor()
        changed["training"]["updates"] = 1200
        with self.assertRaisesRegex(ValueError, "scientific source"):
            verify_successor(old, seal(changed), body)
        expanded = successor()
        expanded["shards"][2]["lease_seconds"] = 4800
        with self.assertRaisesRegex(ValueError, "reduced runtime lease"):
            verify_successor(old, seal(expanded), body)


if __name__ == "__main__":
    unittest.main()
