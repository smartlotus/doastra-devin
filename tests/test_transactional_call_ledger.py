"""Fake callbacks prove no duplicate protected action and conservative UNKNOWN."""
from pathlib import Path
import json
import tempfile
import unittest
from research.bounded_evidence_io import write_json
from research.transactional_call_ledger import CallLedger,PendingUnknown

ROOT=Path(__file__).resolve().parents[1]


class TransactionTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'.runtime/transaction_ledger_fixtures';base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.folder=Path(self.temp.name);self.ledgers=[]
    def tearDown(self):
        for ledger in self.ledgers:ledger.close()
        self.assertIn((ROOT/'.runtime/transaction_ledger_fixtures').resolve(),self.folder.resolve().parents)
        self.temp.cleanup()
    def ledger(self,**kw):
        result=CallLedger(self.folder,dict(cnn=2,unet=200,random=200,scheduler=200),'fixture',**kw)
        self.ledgers.append(result);return result
    def test_one_reservation_and_confirmation_commit_has_monotonic_id(self):
        ledger=self.ledger();calls=[]
        def action(confirm):
            calls.append(1)
            for k,n in dict(cnn=1,unet=100,random=100,scheduler=100).items():confirm(k,n)
        for _ in range(2):ledger.execute(dict(cnn=1,unet=100,random=100,scheduler=100),'generation',action)
        self.assertEqual(calls,[1,1]);self.assertEqual(ledger.state['last_committed_transaction_id'],2)
        self.assertEqual(ledger.state['charged'],ledger.state['confirmed'])
    def test_budget_shortage_does_not_call_protected_action(self):
        ledger=self.ledger();calls=[]
        with self.assertRaises(RuntimeError):ledger.execute(dict(cnn=3),'no_budget',lambda _:calls.append(1))
        self.assertFalse(calls);self.assertEqual(ledger.state['charged']['cnn'],0)
    def test_reservation_failure_prevents_callback_and_further_work(self):
        def writer(path,value,**kw):
            if kw.get('replace'):raise TimeoutError('persistent sharing failure')
            return write_json(path,value,**kw)
        ledger=self.ledger(writer=writer);calls=[]
        with self.assertRaises(TimeoutError):ledger.execute(dict(cnn=1),'blocked',lambda _:calls.append(1))
        self.assertFalse(calls)
        with self.assertRaises(RuntimeError):ledger.reserve(dict(cnn=1),'repeat')
    def test_crash_after_reserve_reentry_refuses_replay(self):
        ledger=self.ledger();ledger.reserve(dict(cnn=1),'crashed');ledger.close()
        successor=self.ledger();calls=[]
        with self.assertRaises(PendingUnknown):successor.execute(dict(cnn=1),'replay',lambda _:calls.append(1))
        self.assertFalse(calls);self.assertEqual(successor.state['charged']['cnn'],1)
        self.assertEqual(successor.state['confirmed']['cnn'],0)
    def test_commit_failure_preserves_disk_reservation_no_refund_no_double_action(self):
        replacements=[0]
        def writer(path,value,**kw):
            if kw.get('replace'):
                replacements[0]+=1
                if replacements[0]==2:raise TimeoutError('commit failed')
            return write_json(path,value,**kw)
        ledger=self.ledger(writer=writer);calls=[]
        def action(confirm):calls.append(1);confirm('cnn')
        with self.assertRaises(TimeoutError):ledger.execute(dict(cnn=1),'generation',action)
        self.assertEqual(calls,[1]);saved=json.loads((self.folder/'LEDGER.json').read_text(encoding='utf8'))
        self.assertEqual(saved['charged']['cnn'],1);self.assertIsNotNone(saved['pending'])
        with self.assertRaises(RuntimeError):ledger.execute(dict(cnn=1),'again',action)
        self.assertEqual(calls,[1])
    def test_partial_callback_commits_unknown_but_never_refunds_reservation(self):
        ledger=self.ledger()
        def action(confirm):confirm('unet',40);raise ValueError('failed generation')
        with self.assertRaises(ValueError):ledger.execute(dict(unet=100),'generation',action)
        row=ledger.state['transactions'][0]
        self.assertEqual(row['unknown']['unet'],60);self.assertEqual(ledger.state['charged']['unet'],100)
        self.assertEqual(ledger.state['confirmed']['unet'],40)
    def test_concurrent_writer_is_refused_without_mutating_target(self):
        ledger=self.ledger();before=(self.folder/'LEDGER.json').read_bytes()
        with self.assertRaises(FileExistsError):CallLedger(self.folder,ledger.caps,'other')
        self.assertEqual((self.folder/'LEDGER.json').read_bytes(),before)


if __name__=='__main__':unittest.main()
