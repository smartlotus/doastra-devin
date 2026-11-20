import copy,json,unittest
from pathlib import Path
from .analyze import *
from .classifier import classify

def fixture(n=942,status='BOUNDED_DERIVED_REPLAY_COMPLETE',extra=0):
    rows=[dict(case=c,t=t,post_integration_time_s=1.,solver_substep_nominal_start_s=.998,sample=SAMPLE,exact_recorded_state_match=False,primary_state_exact=True,derived_dxy_bounded=True,acceptance_contract=CONTRACT,contacts=[]) for c,t in SEQUENCE[:n]]
    done=[];total=0
    for c in ORDER:
        total+=LENGTHS[c]-(127 if c==0 else 0)
        if n>=total:done.append(c)
    started=min(6,max(1,len(done)+(n<942)))
    counts=dict(live_controls=n+extra,live_physics=(n+extra)*50,model_constructors=started,data_constructors=2*started,scientific_reset=started,reset_forward=started,restore_forward=started)
    r=dict(status=status,new_model_forwards=0,training_updates=0,render_calls=0,accepted_controls=n,original_contact_record=False,prior_accepted_controls=127,prior_executed_controls=128,cumulative_executed_controls=128+n+extra,completed_cases=done,native_counts=counts,native_forward_confirmed=dict(reset_forward=started,restore_forward=started),native_forward_total_reserved=2*started,native_forward_total_confirmed=2*started,cpu_seconds=1.,wall_seconds=2.)
    if status=='STOPPED_NO_FURTHER_REPLAY':r['reason']='synthetic stop, not native evidence'
    return rows,r
class Tests(unittest.TestCase):
    def test_complete_and_raw_exact_honesty(self):
        rows,r=fixture();self.assertEqual(validate(rows,r)['accepted'],942)
        g=dict(distance_before_mm=30,distance_after_mm=30,yaw_before_deg=10,yaw_after_deg=10,block_motion_mm=0,target_ee_after_mm=20)
        self.assertEqual(classify(rows[0],g,admission='suffix060_bounded')['category'],'NO_JAW_BLOCK_CONTACT_AT_ENDPOINT')
        self.assertIs(rows[0]['exact_recorded_state_match'],False)
        with self.assertRaisesRegex(ValueError,'PRIOR_NOT_EXACT'):classify(rows[0],g,admission='original057_exact')
    def test_stopped_prefix_reserved_not_completed(self):
        rows,r=fixture(10,'STOPPED_NO_FURTHER_REPLAY',1);self.assertEqual(validate(rows,r)['unaccepted_reserved_controls'],1)
        rows,r=fixture(0,'STOPPED_NO_FURTHER_REPLAY');validate(rows,r)
    def test_reserved_first_control_of_next_case_requires_restore(self):
        rows,r=fixture(53,'STOPPED_NO_FURTHER_REPLAY',1)
        self.assertEqual(validate(rows,r)['unaccepted_reserved_controls'],1)
        self.assertEqual(r['completed_cases'],[0])
        for key in ('model_constructors','scientific_reset','reset_forward','restore_forward'):r['native_counts'][key]=1
        r['native_counts']['data_constructors']=2
        r['native_forward_confirmed']={'reset_forward':1,'restore_forward':1}
        r['native_forward_total_reserved']=r['native_forward_total_confirmed']=2
        with self.assertRaisesRegex(ValueError,'CONSTRUCTOR_PROGRESS'):validate(rows,r)
        # Constructor alone is not enough: missing second restore must also fail.
        rows,r=fixture(53,'STOPPED_NO_FURTHER_REPLAY',1)
        r['native_forward_confirmed']['restore_forward']=1;r['native_forward_total_confirmed']=3
        with self.assertRaisesRegex(ValueError,'RESERVATION_WITHOUT_CASE_RESTORE'):validate(rows,r)
    def test_incomplete_complete(self):
        rows,r=fixture(10)
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_COMPLETE'):validate(rows,r)
    def test_reordered_duplicate_gap(self):
        for mode in range(3):
            rows,r=fixture(10,'STOPPED_NO_FURTHER_REPLAY')
            if mode==0:rows[0],rows[1]=rows[1],rows[0]
            elif mode==1:rows[1]=copy.deepcopy(rows[0])
            else:rows[0]['t']=0
            with self.assertRaisesRegex(ValueError,'NONPREFIX'):validate(rows,r)
    def test_count_and_budget(self):
        for change in ('receipt','controls','physics','cumulative','forward','time'):
            rows,r=fixture()
            if change=='receipt':r['accepted_controls']=941
            if change=='controls':r['native_counts']['live_controls']=943
            if change=='physics':r['native_counts']['live_physics']=47101
            if change=='cumulative':r['cumulative_executed_controls']=1069
            if change=='forward':r['native_forward_confirmed']['restore_forward']=7
            if change=='time':r['wall_seconds']=181
            with self.assertRaises(ValueError):validate(rows,r)
    def test_prior_cannot_be_merged_or_relabelled(self):
        rows,r=fixture();r['prior_executed_controls']=127
        with self.assertRaisesRegex(ValueError,'PRIOR_COUNTS'):validate(rows,r)
        rows,r=fixture();rows[0]['acceptance_contract']='EXACT_REPLAY_COMPLETE';rows[0]['exact_recorded_state_match']=True
        with self.assertRaisesRegex(ValueError,'SUFFIX_CONTRACT'):validate(rows,r)
    def test_schema_and_nonfinite(self):
        for change in ('bool','nan','missing','extra'):
            rows,r=fixture(1,'STOPPED_NO_FURTHER_REPLAY')
            if change=='bool':rows[0]['t']=True
            if change=='nan':rows[0]['post_integration_time_s']=float('nan')
            if change=='missing':del rows[0]['derived_dxy_bounded']
            if change=='extra':rows[0]['source']='prior057'
            with self.assertRaises(ValueError):validate(rows,r)
    def test_preflight(self):
        r=dict(status='NOT_EXECUTED_RUNTIME_OR_PREFLIGHT',reason='synthetic',accepted_controls=0,new_model_forwards=0);validate([],r)
        r['accepted_controls']=1
        with self.assertRaises(ValueError):validate([],r)
    def test_original_identity_and_prefix_only(self):
        pins=read(Path(__file__).with_name('INPUT_PINS.json'))
        for p,s in pins.items():self.assertEqual(sha(ROOT/p),s,p)
        prior=lines(ROOT/PRIOR/'CONTACTS.jsonl');self.assertEqual([(r['case'],r['t']) for r in prior],[(0,t) for t in range(127)])
        for row in prior:row_schema(row,False)
    def test_end_to_end_synthetic_preflight_with_actual_prior(self):
        folder=OUT/'test_fixture';folder.mkdir(exist_ok=True)
        plan=read(ROOT/'reports/project_status_20261028/act_contact_suffix060/PLAN_DRAFT.json')
        plan['status']='FROZEN_SUFFIX060_PRIMARY_EXACT_DXY059'
        pp=folder/'SYNTHETIC_PLAN.json';rp=folder/'RESULT.json'
        pp.write_text(json.dumps(plan));rp.write_text(json.dumps(dict(status='NOT_EXECUTED_RUNTIME_OR_PREFLIGHT',reason='SYNTHETIC_TEST_ONLY',accepted_controls=0,new_model_forwards=0)))
        try:
            s,d=analyze(folder,pp,sha(pp))
            self.assertEqual(s['suffix060']['accepted'],0);self.assertEqual(len(d),127)
            self.assertTrue(all(x['source']=='original057' for x in d))
            self.assertEqual(s['cases'][0]['categories'],{'NO_JAW_BLOCK_CONTACT_AT_ENDPOINT':127})
            self.assertIn('CONTACT NOT OBSERVED',report(s))
            plan['accepted_prefix_sha256']='0'*64;pp.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'PLAN_SCOPE:accepted_prefix_sha256'):analyze(folder,pp,sha(pp))
        finally:
            pp.unlink();rp.unlink();folder.rmdir()
    def test_frozen_plan_required(self):
        p=ROOT/'reports/project_status_20261028/act_contact_suffix060/PLAN_DRAFT.json'
        with self.assertRaisesRegex(ValueError,'PLAN_SCOPE:status'):verify_inputs(p,sha(p))
        with self.assertRaisesRegex(ValueError,'PLAN_SHA_DIFFERS'):verify_inputs(p,'0'*64)
if __name__=='__main__':unittest.main()
