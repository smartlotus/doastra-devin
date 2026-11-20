import tempfile,unittest
from pathlib import Path
from research.act_continuation_20261027.contact050.replay import differences,enforce_plan,Writer,Ledger,OUT
class Checks(unittest.TestCase):
 def test_exact_not_tolerance(self):
  self.assertFalse(differences({'integration':[1.,2.]},{'integration':[1.,2.]}))
  self.assertIn('integration',differences({'integration':[1.,2.+1e-12]},{'integration':[1.,2.]}))
 def test_missing_state_rejected(self):self.assertIn('qvel',differences({}, {'qvel':[0.]}))
 def test_fixed_scope(self):
  p=dict(cases=[0,3,4,2,5,1],max_controls=1069,cpu_seconds=120,wall_seconds=180,output_bytes=10485760,files=[])
  enforce_plan(p);p['max_controls']=1070
  with self.assertRaises(ValueError):enforce_plan(p)
 def test_budget_prevents_1070(self):
  l=Ledger();l.reserve(live_controls=1069)
  with self.assertRaises(RuntimeError):l.reserve(live_controls=1)
 def test_no_renders(self):
  with self.assertRaises(RuntimeError):Ledger().charge('renders')
 def test_writer_cap_before_write(self):
  # No file is created when the cap is exceeded.
  w=Writer(OUT,1048576)
  with self.assertRaises(RuntimeError):w.write('NEVER_CREATED.json',{'x':1})
  self.assertFalse((OUT/'NEVER_CREATED.json').exists())
if __name__=='__main__':unittest.main()
