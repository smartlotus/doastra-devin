"""Verify the transformed worker's reflected block and same-head handback."""
import ast
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import opposite
import test_intervention


class ReflectedHandback(unittest.TestCase):
    def fixture(self):
        scope, args, actions, histories, comparisons, original, _ = (
            test_intervention.HandbackTests().setup_trial())
        tree = ast.parse(opposite.worker_source())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("require", "reflected_block", "trial")]
        exec(compile(ast.Module(body=functions, type_ignores=[]), "reflected-handback", "exec"), scope)
        reflected = np.tile(np.array([.10000001, .1], dtype=np.float32), (6, 1))
        args[1]["opposite_delta_sha256"] = sha256(reflected.tobytes()).hexdigest()
        args[2] = "OPPOSITE_DELTA"
        return scope, args, actions, histories, comparisons, original, reflected

    def test_only_reflected_block_precedes_normal_continuation(self):
        scope, args, actions, histories, comparisons, original, reflected = self.fixture()
        with TemporaryDirectory() as folder:
            result = scope["trial"](*args, Path(folder))
        self.assertEqual((result["status"], result["absolute_terminal_control"]), ("TIMEOUT", 1000))
        np.testing.assert_array_equal([row[1] for row in actions[:6]], reflected)
        np.testing.assert_array_equal([row[1] for row in actions[6:]], original)
        self.assertEqual(histories, [[987, 988], [987, 988], [993, 994]])
        self.assertTrue(all(row[2] == 1 for row in actions))
        self.assertEqual(comparisons, [])

    def test_invalid_reflected_hash_or_envelope_spends_zero_controls(self):
        for invalid_hash in (True, False):
            with self.subTest(invalid_hash=invalid_hash):
                scope, args, actions, *_ = self.fixture()
                if invalid_hash:
                    args[1]["opposite_delta_sha256"] = "0" * 64
                else:
                    args[0]["action_bounds_m"][0][0] = .11
                with TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "reflected block"):
                    scope["trial"](*args, Path(folder))
                self.assertEqual(actions, [])


class UnsentRenewal(unittest.TestCase):
    def test_expired_notebook_keeps_bytes_and_a_save_intent_blocks_renewal(self):
        previous = "2026-11-17T03:18:01.112812+00:00"
        now = datetime.fromisoformat("2026-11-17T04:00:00+00:00")
        spec = dict(contract_id="fixture", sources=[], kernel_sources=[])
        with TemporaryDirectory(dir=opposite.FIRST_WORK.parent) as folder:
            work = Path(folder).resolve()
            shard = work / "shard_01"
            shard.mkdir()
            book = shard / "notebook.ipynb"
            opposite.base.write(book, {"cells": [{"source": [f"deadline = {previous!r}\n"]}]})
            original = book.read_bytes()
            prepared = dict(spec, shard=1, ref=opposite.REF, latest_compute_start_utc=previous,
                            notebook=opposite.base.proof(book), automatic_replay=False)
            opposite.base.write(shard / "SHARD_PREPARED.json", prepared)

            with patch.object(opposite, "WORK", work):
                with self.assertRaisesRegex(ValueError, "unexpired"):
                    opposite.renew_unsent(spec, datetime.fromisoformat("2026-11-17T03:00:00+00:00"))
                evidence = opposite.renew_unsent(spec, now)
                self.assertEqual((work / evidence["archived_original"] / book.name).read_bytes(), original)
                latest = evidence["current"]["latest_compute_start_utc"]
                self.assertEqual(book.read_bytes(), original.replace(previous.encode(), latest.encode()))
                self.assertEqual(evidence["original"], prepared)

                opposite.base.write(shard / "SAVE_ATTEMPT.json", {"ref": opposite.REF})
                with self.assertRaisesRegex(ValueError, "unsent"):
                    opposite.renew_unsent(spec, datetime.fromisoformat("2026-11-17T08:00:00+00:00"))
                self.assertEqual(book.read_bytes(), original.replace(previous.encode(), latest.encode()))


if __name__ == "__main__":
    unittest.main()
