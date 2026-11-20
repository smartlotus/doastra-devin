"""Synthetic counterexamples test validators, not scientific performance."""
import copy
import unittest
import analyze as a

class Tests(unittest.TestCase):
    def fixture(self):
        rows = [dict(sample_id='train:x:2', sample_sha256='a', cohort='base30_fit', immediate_teacher_action=[0,0,0,1]),
                dict(sample_id='development:941001:0', sample_sha256='b', cohort='retained_development', saved_raw_action=[0,0,0,-1])]
        plan = dict(identity={'checkpoint_sha256':'fixed'}, requests=rows)
        prediction = dict(plan_sha256=a.sha(a.packed(plan)), identity=plan['identity'].copy(),
                          semantics='reset_immediate_raw_action_v1', rows=[
                              dict(sample_id=r['sample_id'], sample_sha256=r['sample_sha256'], raw_action=[0,0,0,-1]) for r in rows])
        return plan, prediction

    def test_development_is_not_supervised_error(self):
        plan,p = self.fixture(); result = a.score(plan,p)
        self.assertIsNone(result['development_supervised_error'])
        self.assertEqual(result['fit_immediate_error']['closing']['gripper_mae'],2)
        self.assertEqual(result['development_reproduction_discrepancy']['mae_per_dimension'],[0]*4)

    def test_bad_imports(self):
        plan,p = self.fixture()
        mutations = [lambda x:x['rows'].pop(), lambda x:x['rows'].append(x['rows'][0]),
                     lambda x:x['rows'].__setitem__(1, x['rows'][0]),
                     lambda x:x['identity'].__setitem__('checkpoint_sha256','wrong'),
                     lambda x:x.__setitem__('plan_sha256','wrong'),
                     lambda x:x['rows'][0].__setitem__('sample_sha256','wrong'),
                     lambda x:x['rows'][0].__setitem__('sample_id','other'),
                     lambda x:x['rows'][0].__setitem__('raw_action',[0,0,0,float('nan')]),
                     lambda x:x.__setitem__('semantics','queued_offset3')]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                bad=copy.deepcopy(p); mutate(bad)
                with self.assertRaises(ValueError): a.score(plan,bad)

    def test_transition_and_dedup(self):
        frames=a.selected_frames([[0,0,0,g] for g in [-1,-1,1,1,-1]])
        self.assertEqual([f for f,_ in frames],[1,2,3])
        self.assertIn('first_open_to_close',dict(frames)[2])
        self.assertEqual(a.selected_frames([[0,0,0,-1]]),[(0,['middle_open_by_index'])])

    def test_absent_close_is_null_not_zero_error(self):
        m=a.metrics([[0,0,0,-1]],[[0,0,0,-1]])
        self.assertIsNone(m['closing']['gripper_mae'])

    def test_wrong_student_binding(self):
        d=dict(model_sha256='m',fresh_data_contract_id='d',model_id='id',dose=30,optimizer_seed=1,checkpoint_sha256='c')
        b=dict(model_sha256='m',data_contract_id='d',item=dict(id='id',dose=30,seed=1))
        c=dict(sha256='c',step=10000)
        a.verify_binding(b,d,c)
        for key in ('model_sha256','data_contract_id','item'):
            bad=copy.deepcopy(b);bad[key]='wrong'
            with self.assertRaises(ValueError): a.verify_binding(bad,d,c)
        with self.assertRaises(ValueError): a.verify_binding(b,d,dict(sha256='other',step=10000))

if __name__ == '__main__': unittest.main()
