"""Isolated control-flow fixtures. No provider requests or scientific receipts."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import native_continuation as queue


class FakeOperations:
    def __init__(self):
        self.spec = dict(shards=[dict(id=i,lease_seconds=2460) for i in range(1,5)])
        self.clock = queue.stamp("2026-11-14T00:00:00+00:00")
        self.states = {i:dict(prepared=i==1,intent=False,saved=False,transfer=False,accepted=False,audited=False) for i in range(1,5)}
        self.calls = []
        self.quotas = [dict(totalTimeAllowed="108000s",timeUsed="0s",timeReserved="0s",isPayToScaleEnabled=False)]
        self.audit_failure = False
        self.stop_on_wait = False
        self.read_failures = 0
        self.submit_uncertain = False

    def now(self): return self.clock
    def guard(self,shard):
        if self.stop_on_wait and self.clock > queue.stamp("2026-11-14T00:00:00+00:00"):
            raise queue.Halt("PAUSED","CPU fixture STOP")
    def wait(self,seconds,shard):
        self.calls.append(("wait",shard))
        self.clock += seconds
        self.guard(shard)
    def state(self,shard): return dict(self.states[shard])
    def note(self,*args,**kwargs): pass
    def expires(self,shard): return queue.stamp(queue.FIRST_DEADLINE)
    def quota(self):
        value = self.quotas[0]
        if len(self.quotas)>1: self.quotas.pop(0)
        self.calls.append(("quota",None))
        return value
    def prefix(self,shard):
        if not all(self.states[i]["audited"] for i in range(1,shard)):
            raise ValueError("No genuine audited prefix (CPU fixture)")
    def invoke(self,operation,shard):
        self.calls.append((operation,shard))
        state = self.states[shard]
        if operation == "prepare":
            self.prefix(shard)
            state["prepared"] = True
        elif operation == "submit":
            state["intent"] = True
            if self.submit_uncertain:
                raise queue.Halt("NEEDS_RECONCILIATION","uncertain Save fixture")
            state["saved"] = True
        elif operation == "publish":
            state["transfer"] = True
        elif operation == "observe":
            if self.read_failures:
                self.read_failures -= 1
                raise queue.Halt("NEEDS_RECONCILIATION","unavailable read fixture")
            if state["transfer"]:
                state["accepted"] = True
                return dict(status="B02A_SHARD_ARCHIVED")
            return dict(provider_status="COMPLETE")
        return {}
    def audit(self,shard):
        self.calls.append(("audit",shard))
        if self.audit_failure:
            raise queue.Halt("NEEDS_RECONCILIATION","incomplete archived scientific result")
        assert self.states[shard]["accepted"]
        self.states[shard]["audited"] = True
    def aggregate(self):
        self.prefix(5)
        self.calls.append(("aggregate",None))
        return dict(status="CPU_FIXTURE_ONLY")


class ContinuationFixtures(unittest.TestCase):
    def test_four_original_shards_only_follow_archived_audits(self):
        ops = FakeOperations()
        self.assertEqual(queue.sequence(ops)["status"],"MATRIX_RECONCILED")
        self.assertEqual([s for op,s in ops.calls if op == "submit"],[1,2,3,4])
        for i in range(2,5):
            self.assertLess(ops.calls.index(("audit",i-1)),ops.calls.index(("prepare",i)))
        self.assertEqual(ops.calls[-1],("aggregate",None))

    def test_quota_wait_covers_all_remaining_not_one_lease(self):
        ops = FakeOperations()
        ops.quotas.insert(0,dict(totalTimeAllowed="108000s",timeUsed="105000s",timeReserved="0s"))
        queue.sequence(ops)
        self.assertLess(ops.calls.index(("wait",1)),ops.calls.index(("submit",1)))

    def test_paid_stop_and_expiration_do_not_save(self):
        for expected in ("PAID_CAPACITY_REFUSED","PAUSED","PREPARATION_EXPIRED"):
            with self.subTest(expected=expected):
                ops = FakeOperations()
                if expected == "PAID_CAPACITY_REFUSED": ops.quotas[0]["isPayToScaleEnabled"] = True
                if expected == "PAUSED":
                    ops.quotas[0]["timeUsed"] = "107900s"
                    ops.stop_on_wait = True
                if expected == "PREPARATION_EXPIRED": ops.clock = queue.stamp(queue.FIRST_DEADLINE)
                with self.assertRaises(queue.Halt) as raised: queue.sequence(ops)
                self.assertEqual(raised.exception.status,expected)
                self.assertFalse(any(op == "submit" for op,s in ops.calls))

    def test_original_ambiguous_save_never_replayed(self):
        for original_intent in (True,False):
            ops = FakeOperations()
            ops.states[1]["intent"] = original_intent
            ops.submit_uncertain = True
            with self.assertRaises(queue.Halt): queue.sequence(ops)
            self.assertEqual(sum(op == "submit" for op,s in ops.calls),0 if original_intent else 1)
            self.assertFalse(ops.states[2]["prepared"])

    def test_failed_full_audit_cannot_prepare_successor(self):
        ops = FakeOperations()
        ops.audit_failure = True
        with self.assertRaises(queue.Halt): queue.sequence(ops)
        self.assertTrue(ops.states[1]["accepted"])
        self.assertFalse(ops.states[1]["audited"])
        self.assertEqual([s for op,s in ops.calls if op == "submit"],[1])
        self.assertFalse(ops.states[2]["prepared"])

    def test_unavailable_reads_retry_only_reads_and_stop_after_three(self):
        ops = FakeOperations()
        ops.read_failures = 3
        with self.assertRaisesRegex(queue.Halt,"Three same-identity"): queue.sequence(ops)
        self.assertEqual([op for op,s in ops.calls if op == "observe"],["observe"]*3)
        self.assertEqual([s for op,s in ops.calls if op == "submit"],[1])

    def test_completed_audit_skips_compute_but_validates_prefix(self):
        ops = FakeOperations()
        ops.states[1].update(intent=True,saved=True,transfer=True,accepted=True,audited=True)
        queue.sequence(ops)
        self.assertNotIn(("submit",1),ops.calls)
        self.assertNotIn(("observe",1),ops.calls)

    def test_provider_terminal_and_uncertain_publication_do_not_continue(self):
        for terminal in ("ERROR","CANCELED","CANCELLED","UNCERTAIN_PUBLISH"):
            with self.subTest(terminal=terminal):
                ops = FakeOperations()
                original = ops.invoke
                def invoke(operation,shard):
                    if terminal != "UNCERTAIN_PUBLISH" and operation == "observe":
                        ops.calls.append((operation,shard))
                        return dict(provider_status=terminal)
                    if terminal == "UNCERTAIN_PUBLISH" and operation == "publish":
                        ops.calls.append((operation,shard))
                        raise queue.Halt("NEEDS_RECONCILIATION","Uncertain original publication")
                    return original(operation,shard)
                ops.invoke = invoke
                with self.assertRaises(queue.Halt) as raised: queue.sequence(ops)
                self.assertEqual(raised.exception.status,"NEEDS_RECONCILIATION" if terminal == "UNCERTAIN_PUBLISH" else "PROVIDER_TERMINAL_FAILURE")
                self.assertEqual(sum(op == "publish" for op,s in ops.calls),int(terminal == "UNCERTAIN_PUBLISH"))
                self.assertFalse(ops.states[2]["prepared"])

    def test_second_dispatch_never_creates_another_process(self):
        with tempfile.TemporaryDirectory(dir=queue.ROOT/".runtime/ab_b_local_20261110",prefix="continuation-CPU-FIXTURE-") as temporary:
            folder = Path(temporary)
            queue.write(folder/"REQUEST.json",dict(CPU_FIXTURE_ONLY=True),exclusive=True)
            with patch.object(queue,"CONTROL",folder),patch.object(queue,"Operations",return_value=FakeOperations()),patch.object(queue.subprocess,"run") as dispatch:
                result = queue.start()
            self.assertEqual(result["status"],"EXISTING_DISPATCH_REQUIRES_READBACK")
            dispatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
