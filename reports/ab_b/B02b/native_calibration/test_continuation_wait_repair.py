"""Boundary-race reproduction and pre-Save-only recovery; no cloud calls."""
import ast
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import native_continuation as queue


class WaitRepair(unittest.TestCase):
    def test_old_actual_source_reproduces_negative_sleep_at_guard_boundary(self):
        saved=json.loads((queue.HERE/"CONTINUATION001_SOURCE_SNAPSHOT.json").read_bytes())
        tree=ast.parse(saved["native_continuation_source"])
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Operations")
        old=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="wait"))
        def sleep(seconds):
            if seconds<0: raise ValueError("sleep length must be non-negative")
        namespace=dict(time=SimpleNamespace(sleep=sleep))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[old],type_ignores=[])),"actual-prior-wait","exec"),namespace)
        ops=SimpleNamespace(now=Mock(side_effect=[0,.9999,1.0001]),guard=Mock())
        with self.assertRaisesRegex(ValueError,"non-negative"):
            namespace["wait"](ops,1,1)

    def test_new_monotonic_wait_handles_boundary_and_preserves_stop(self):
        ops=object.__new__(queue.Operations)
        ops.guard=Mock()
        with patch.object(queue.time,"monotonic",side_effect=[0,1.0001]),patch.object(queue.time,"sleep") as sleep:
            ops.wait(1,1)
            sleep.assert_not_called()
        with patch.object(queue.time,"monotonic",side_effect=[100,100,130,160,161]),patch.object(queue.time,"sleep") as sleep:
            ops.wait(61,1)
            self.assertEqual([c.args[0] for c in sleep.call_args_list],[30,30,1])
        ops.guard=Mock(side_effect=queue.Halt("PAUSED","fixture STOP"))
        with patch.object(queue.time,"monotonic",return_value=0),patch.object(queue.time,"sleep") as sleep:
            with self.assertRaises(queue.Halt):ops.wait(0,1)
            sleep.assert_not_called()

    def test_recovery_rejects_live_owner_and_any_scientific_intent(self):
        with tempfile.TemporaryDirectory(dir=queue.ROOT/".runtime/ab_b_local_20261110",prefix="wait-recovery-CPU-FIXTURE-") as temporary:
            runtime=Path(temporary)
            for name in ("CONTRACT_FROZEN.json","CONTINUATION_RECOVERY_002.json"):
                (runtime/name).write_bytes((queue.RUNTIME/name).read_bytes())
            previous=runtime/"continuation_001";previous.mkdir()
            for name in ("OWNER.json","REQUEST.json","REPORT.json"):
                (previous/name).write_bytes((queue.RUNTIME/"continuation_001"/name).read_bytes())
            owner=json.loads((previous/"OWNER.json").read_bytes())
            process=SimpleNamespace(create_time=lambda:owner["created"]+1)
            with patch.object(queue,"RUNTIME",runtime),patch("psutil.Process",return_value=process):
                self.assertEqual(queue.recovery_proof(),queue.entry.base.proof(runtime/"CONTINUATION_RECOVERY_002.json"))
                shard=runtime/"shard_01";shard.mkdir();(shard/"SAVE_ATTEMPT.json").write_text("{}")
                with self.assertRaisesRegex(ValueError,"submitted or uncertain"):queue.recovery_proof()
            with patch.object(queue,"RUNTIME",runtime),patch("psutil.Process",return_value=SimpleNamespace(create_time=lambda:owner["created"])):
                with self.assertRaisesRegex(ValueError,"still live"):queue.recovery_proof()


if __name__=="__main__":unittest.main()
