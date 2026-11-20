"""SYNTHETIC ONLY: verifies arithmetic/categories, never native/contact evidence."""
import copy,unittest
from .analyze import classify,interpret,SAMPLE

def contact(force=1.,active=True,pair=True):
 return dict(contact_index=0,geom_ids=[1,2],geom_names=[None,None],body_ids=[1,2],body_names=['Fixed_Jaw','T_block'] if pair else ['T_block','floor'],jaw_block=pair,distance_m=0.,position_world_m=[0.]*3,frame_rowmajor=[1.,0.,0.,0.,1.,0.,0.,0.,1.],constraint_address=0 if active else -1,dimension=3,force_torque_contact_frame=[force,0.,0.,0.,0.,0.])
def row(contacts,t=0):return dict(case=0,t=t,post_integration_time_s=1.002+t*.1,solver_substep_nominal_start_s=1.+t*.1,sample=SAMPLE,exact_recorded_state_match=True,contacts=contacts)
def geometry():return dict(block_motion_mm=.05,yaw_before_deg=10.,yaw_after_deg=9.95,distance_before_mm=14.,distance_after_mm=16.,target_ee_after_mm=2.)
class Checks(unittest.TestCase):
 def test_absent_is_endpoint_only(self):self.assertEqual(classify(row([]),geometry())['category'],'NO_JAW_BLOCK_CONTACT_AT_ENDPOINT')
 def test_scene_contact_not_jaw(self):self.assertEqual(classify(row([contact(pair=False)]),geometry())['jaw_block_contacts'],0)
 def test_inactive_or_zero_not_loaded(self):
  for c in (contact(active=False),contact(force=0.)):
   self.assertEqual(classify(row([c]),geometry())['category'],'DETECTED_NO_NONZERO_ACTIVE_WRENCH')
 def test_small_translation_and_error_change_not_force_adequacy(self):
  x=classify(row([contact(force=2.)]),geometry());self.assertEqual(x['sum_loaded_force_magnitudes_n'],2.);self.assertEqual(x['category'],'LOADED_ENDPOINT_SMALL_TRANSLATION_AND_YAW_ERROR_CHANGE');self.assertTrue(x['position_lost_while_yaw_improved'])
 def test_motion_counterexample(self):
  g=geometry();g['block_motion_mm']=9.
  self.assertEqual(classify(row([contact()]),g)['category'],'LOADED_ENDPOINT_BLOCK_MOTION_PRESENT')
 def test_synthetic_prefix_preserves_unobserved_cases(self):
  summary,detail=interpret([row([])],dict(status='STOPPED_NO_FURTHER_REPLAY',accepted_controls=1),{(0,0):geometry()},{i:[] for i in range(6)},synthetic=True)
  self.assertEqual(summary['status'],'SYNTHETIC_COMPUTATION_TEST_ONLY');self.assertEqual(summary['cases'][3]['category_counts'],{});self.assertEqual(summary['cases'][3]['coverage'],'NONE')
 def test_duplicate_and_receipt_mismatch_rejected(self):
  for rows,n in (([row([]),row([])],2),([row([])],0)):
   with self.assertRaises(ValueError):interpret(rows,dict(status='STOPPED_NO_FURTHER_REPLAY',accepted_controls=n),{(0,0):geometry()},{i:[] for i in range(6)},synthetic=True)
 def test_nonfinite_and_false_body_label_rejected(self):
  c=contact(float('nan'))
  with self.assertRaises(ValueError):classify(row([c]),geometry())
  c=contact();c['jaw_block']=False
  with self.assertRaises(ValueError):classify(row([c]),geometry())
 def test_empty_preflight_not_no_contact_evidence(self):
  summary,_=interpret([],dict(status='NOT_EXECUTED_RUNTIME_OR_PREFLIGHT',accepted_controls=0),{},{i:[] for i in range(6)})
  self.assertEqual(summary['status'],'NO_ACCEPTED_CONTACT_SAMPLES');self.assertTrue(all(x['coverage']=='NONE' for x in summary['cases']))
if __name__=='__main__':unittest.main()
