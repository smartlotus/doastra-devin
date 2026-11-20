"""Production Ledger/helper tests plus a removed-charge mutation counterexample."""
import ast,inspect,unittest
from pathlib import Path
from types import SimpleNamespace
from . import replay
class Checks(unittest.TestCase):
 def test_six_reset_and_restore_count_twelve(self):
  ledger=replay.Ledger();calls=[];mj=SimpleNamespace(mj_forward=lambda m,d:calls.append((m,d)))
  for i in range(6):
   ledger.charge('forward_calls');mj.mj_forward('model','reset');ledger.confirm_forward('reset_forward')
   replay.restore_forward(ledger,mj,'model','restore')
  self.assertEqual(len(calls),12);self.assertEqual(ledger.counts,{'reset_forward':6,'restore_forward':6});self.assertEqual(ledger.forward_confirmed,ledger.counts)
 def test_seventh_restore_rejected_before_backend(self):
  l=replay.Ledger();calls=[];mj=SimpleNamespace(mj_forward=lambda *a:calls.append(a))
  for _ in range(6):replay.restore_forward(l,mj,None,None)
  with self.assertRaises(RuntimeError):replay.restore_forward(l,mj,None,None)
  self.assertEqual(len(calls),6)
 def test_removed_charge_mutation_is_detected(self):
  # Execute the production helper source after removing exactly the defective operation.
  source=inspect.getsource(replay.restore_forward);mutant=source.replace(" ledger.charge('restore_forward')\n",'');self.assertNotEqual(source,mutant)
  ns={};exec(mutant,ns);l=replay.Ledger();calls=[];mj=SimpleNamespace(mj_forward=lambda *a:calls.append(a))
  with self.assertRaisesRegex(RuntimeError,'UNRESERVED_FORWARD'):ns['restore_forward'](l,mj,None,None)
  self.assertEqual(len(calls),1);self.assertEqual(l.counts,{})
 def test_failed_native_return_not_confirmed(self):
  def fail(*a):raise ValueError('native failed')
  l=replay.Ledger()
  with self.assertRaises(ValueError):replay.restore_forward(l,SimpleNamespace(mj_forward=fail),None,None)
  self.assertEqual(l.counts,{'restore_forward':1});self.assertEqual(l.forward_confirmed,{})
 def test_worker_cannot_bypass_helper(self):
  tree=ast.parse(inspect.getsource(replay.worker));calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
  self.assertFalse(any(isinstance(n.func,ast.Attribute) and n.func.attr=='mj_forward' for n in calls))
  self.assertEqual(sum(isinstance(n.func,ast.Name) and n.func.id=='restore_forward' for n in calls),1)
 def test_original_reset_charge_contract(self):
  p=replay.NATIVE/'pusht_r2/world.py';self.assertEqual(replay.sha(p),replay.WORLD_SHA)
  tree=ast.parse(p.read_text());reset=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='reset')
  calls=sorted([n for n in ast.walk(reset) if isinstance(n,ast.Call)],key=lambda n:n.lineno)
  charges=[n for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='charge' and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=='forward_calls']
  forwards=[n for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='mj_forward']
  self.assertEqual(len(charges),1);self.assertEqual(len(forwards),1);self.assertLessEqual(charges[0].lineno,forwards[0].lineno)
 def test_reset_cap_and_fixed_physics(self):
  l=replay.Ledger()
  for _ in range(6):l.charge('forward_calls')
  with self.assertRaises(RuntimeError):l.charge('forward_calls')
  l.reserve(live_controls=1069,live_physics=53450)
  with self.assertRaises(RuntimeError):l.reserve(live_physics=1)
if __name__=='__main__':unittest.main()
