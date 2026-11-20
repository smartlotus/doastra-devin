"""Consequential contract tests only; no GPU or native simulator construction."""
from pathlib import Path
import copy
import tempfile
import unittest
from research import teacher_task_screen_20261019 as screen


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=screen.ROOT/'.runtime')
        self.run=Path(self.tmp.name)
        self.c=dict(digest='x',caps=dict(attempts=23,qualification_attempts=1,controls=4,
            output_bytes=10000000,free_floor_bytes=0,stage_s=dict(preparation=100,screen=100,audit=100),total_s=300),
            conditions=[dict(id=k) for k in ('home','target_x_m030','target_x_p030','target_y_m030','target_y_p030')],
            gate_scope='development only')
        screen.io.write_json(self.run/'BUDGET.json',dict(contract_digest='x',status='PREPARED',actual={},
            spent_s=dict(preparation=0.,screen=0.,audit=0.),pending=None,session_open=None,committed_units={},qualification=None))
    def tearDown(self):self.tmp.cleanup()
    def test_unknown_reservation_never_replayed(self):
        b=screen.Ledger(self.c,self.run);b.reserve('u')
        restored=screen.Ledger(self.c,self.run)
        with self.assertRaises(RuntimeError):restored.reserve('u')
        self.assertEqual(restored.s['actual']['attempts'],1)
    def test_counter_cap_checked_before_spending(self):
        b=screen.Ledger(self.c,self.run);b.count('controls',4)
        with self.assertRaises(RuntimeError):b.count('controls')
        self.assertEqual(b.s['actual']['controls'],4)
    def test_committed_identity_not_overwritten_on_resume(self):
        b=screen.Ledger(self.c,self.run);b.reserve('u')
        p=self.run/'receipt.json';screen.exclusive(p,dict(result='negative'))
        b.commit('u',p)
        restored=screen.Ledger(self.c,self.run)
        self.assertIsNone(restored.s['pending'])
        with self.assertRaises(RuntimeError):restored.reserve('u')
        self.assertEqual(restored.s['committed_units']['u']['sha256'],screen.io.sha256_file(p))
    def test_unknown_and_invalid_do_not_pass_gate_or_shrink_denominator(self):
        rows=[dict(condition=w['id'],valid=True,success=True) for _ in range(4) for w in self.c['conditions']]
        self.assertTrue(screen.gate(rows,self.c)['full_gate_pass'])
        self.assertFalse(screen.gate(rows[:-1],self.c)['full_gate_pass'])
        rows[-1]['valid']=False
        result=screen.gate(rows,self.c)
        self.assertFalse(result['full_gate_pass']);self.assertEqual(result['ood_registered'],16)
    def test_each_window_gate_is_required(self):
        rows=[dict(condition=w['id'],valid=True,success=True) for _ in range(4) for w in self.c['conditions']]
        for r in [r for r in rows if r['condition']=='target_y_p030'][:3]:r['success']=False
        self.assertEqual(screen.gate(rows,self.c)['ood_successes'],13)
        self.assertFalse(screen.gate(rows,self.c)['full_gate_pass'])
    def test_status_observer_does_not_write_or_control(self):
        original=screen.RUN
        try:
            screen.RUN=self.run
            before={p.name:p.read_bytes() for p in self.run.iterdir()}
            screen.status()
            self.assertEqual(before,{p.name:p.read_bytes() for p in self.run.iterdir()})
        finally:screen.RUN=original


if __name__=='__main__':unittest.main()
