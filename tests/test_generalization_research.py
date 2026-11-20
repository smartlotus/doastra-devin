"""Research design leakage, deterministic acquisition and independent-unit accounting."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.generalization.contracts import audit_catalog, compile_plan, digest, select_members, validate_design, write_new
from research.generalization.acquisition import allocate, paired_scores
from research.generalization.analysis import summarize


def design():
    return json.loads((ROOT/'plans/20260922_long_term_generalization/PILOT_DESIGN.json').read_text())


def catalog():
    config=design();rows=[];seed=120000
    for cohort in config['cohorts']:
        for cell,count in config['candidate_pool'].items():
            for _ in range(count):
                rows.append({'id':f'episode-{seed}','sha256':digest(seed),'seed':seed,'cohort':cohort,
                             'cell':cell,'split':'train','accepted':True,'source':'simulation_expert'})
                seed+=1
    return rows


class DesignTests(unittest.TestCase):
    def test_twelve_training_runs_have_fixed_data_across_optimizer_seeds(self):
        result=compile_plan(design(),catalog())
        self.assertEqual(result['counts']['training_runs'],12)
        self.assertEqual(result['counts']['evaluation_episodes'],15600)
        self.assertEqual(result['counts']['required_accepted_candidates'],120)
        self.assertFalse(result['execution_enabled'])
        jobs=result['training_jobs']
        self.assertEqual(len({job['id'] for job in jobs}),12)
        for cohort in design()['cohorts']:
            for allocation in design()['allocations']:
                selected=[job['demonstration_ids'] for job in jobs if job['cohort']==cohort and job['allocation']==allocation]
                self.assertEqual(selected[0],selected[1]);self.assertEqual(len(selected[0]),20)

    def test_plan_without_new_data_does_not_claim_binding(self):
        result=compile_plan(design())
        self.assertFalse(result['data_membership_bound'])
        self.assertTrue(all(job['demonstration_ids'] is None for job in result['training_jobs']))

    def test_job_identity_binds_data_bytes_and_is_stable_under_catalog_reordering(self):
        rows=catalog();first=compile_plan(design(),rows)
        reordered=compile_plan(design(),list(reversed(rows)))
        self.assertEqual(first,reordered)
        changed=copy.deepcopy(rows)
        for row in changed:row['sha256']=digest(['changed',row['sha256']])
        second=compile_plan(design(),changed)
        self.assertTrue(set(j['id'] for j in first['training_jobs']).isdisjoint(j['id'] for j in second['training_jobs']))
        unbound=compile_plan(design())
        self.assertTrue(set(j['id'] for j in first['training_jobs']).isdisjoint(j['id'] for j in unbound['training_jobs']))

    def test_test_seeds_cannot_overlap_development(self):
        config=design();config['seed_windows']['confirmation']=config['seed_windows']['development']
        with self.assertRaisesRegex(ValueError,'seed leakage'):validate_design(config)

    def test_known_historical_seed_collision_refuses(self):
        with self.assertRaisesRegex(ValueError,'overlaps'):
            compile_plan(design(),occupied=[{'start':120001,'end':120005,'source':'known collection'}])

    def test_execution_flag_cannot_be_turned_on(self):
        config=design();config['execution_enabled']=True
        with self.assertRaisesRegex(ValueError,'never enables'):validate_design(config)

    def test_nonfinite_geometry_and_unregistered_primary_endpoint_refuse(self):
        config=design();config['evaluation_conditions'][1]['delta']=[float('nan'),0]
        with self.assertRaisesRegex(ValueError,'finite'):validate_design(config)
        config=design();config['analysis']['primary_conditions']=['selected_after_results']
        with self.assertRaisesRegex(ValueError,'primary estimand'):validate_design(config)

    def test_duplicate_source_content_across_cohorts_refuses(self):
        rows=catalog();rows[-1]['sha256']=rows[0]['sha256']
        with self.assertRaisesRegex(ValueError,'duplicate'):audit_catalog(rows)

    def test_reset_reuse_across_cohorts_refuses(self):
        rows=catalog();rows[-1]['seed']=rows[0]['seed']
        with self.assertRaisesRegex(ValueError,'crosses cohorts'):audit_catalog(rows)

    def test_validation_reset_reuse_refuses_even_with_different_content(self):
        rows=catalog();extra=dict(rows[0],id='heldout',sha256=digest('heldout'),split='validation')
        with self.assertRaisesRegex(ValueError,'held-out'):audit_catalog(rows+[extra])

    def test_balance_selects_four_per_cell_without_changing_global_rng(self):
        import random
        rows=catalog();state=random.getstate();config=design()
        selected=select_members(rows,config,'cohort_01','balanced')
        self.assertEqual(random.getstate(),state)
        for cell in config['candidate_pool']:
            self.assertEqual(sum(r['id'] in selected and r['cell']==cell for r in rows),4)
        self.assertEqual(selected,select_members(list(reversed(rows)),config,'cohort_01','balanced'))

    def test_incomplete_qualified_pool_is_not_silently_used(self):
        rows=catalog();rows[0]['accepted']=False
        with self.assertRaisesRegex(ValueError,'incomplete'):compile_plan(design(),rows)

    def test_new_artifact_does_not_overwrite_existing_or_escape_root(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as tmp:
            path=Path(tmp)/'plan.json';write_new(path,{'original':True})
            with self.assertRaises(FileExistsError):write_new(path,{})
            self.assertEqual(json.loads(path.read_text()),{'original':True})
        with self.assertRaisesRegex(ValueError,'inside'):
            write_new(ROOT.parent/'outside-not-written.json',{})


class AcquisitionTests(unittest.TestCase):
    def payload(self):
        rows=[]
        for seed in range(124000,124010):
            rows += [{'condition':'home','reset_seed':seed,'valid':True,'success':True},
                     {'condition':'hard','reset_seed':seed,'valid':True,'success':False},
                     {'condition':'easy','reset_seed':seed,'valid':True,'success':True}]
        return {'schema':'paired-development-outcomes-v1','split':'development','checkpoint_id':'fixed',
                'records':rows}

    def scores(self,payload=None):
        return paired_scores(payload or self.payload(),['home','hard','easy'],[124000,124099])

    def test_paired_failure_ranks_above_success_with_equal_home_protection(self):
        scores=self.scores();result=allocate(scores,20,home_fraction=.2)
        self.assertEqual(result['quotas']['home'],4)
        self.assertEqual(sum(result['quotas'].values()),20)
        self.assertGreater(result['quotas']['hard'],result['quotas']['easy'])
        self.assertFalse(result['method_validated'])

    def test_all_home_failures_trigger_uniform_fallback_not_fake_spatial_risk(self):
        payload=self.payload()
        for r in payload['records']:
            if r['condition']=='home':r['success']=False
        scores=self.scores(payload);self.assertTrue(all(r['score'] is None for r in scores))
        result=allocate(scores,20)
        self.assertEqual(result['mode'],'UNIFORM_FALLBACK')
        self.assertEqual(result['quotas']['hard'],result['quotas']['easy'])

    def test_confirmation_cannot_be_relabelled_without_seed_check(self):
        payload=self.payload();payload['split']='confirmation'
        with self.assertRaisesRegex(ValueError,'development only|development outcomes only'):self.scores(payload)
        payload['split']='development';payload['records'][0]['reset_seed']=128000
        with self.assertRaisesRegex(ValueError,'outside'):self.scores(payload)

    def test_invalid_on_one_side_is_removed_from_paired_denominator(self):
        payload=self.payload();payload['records'][1]['valid']=False
        self.assertEqual(self.scores(payload)[0]['pairs'],9)

    def test_duplicate_and_string_boolean_refuse(self):
        payload=self.payload();payload['records'].append(dict(payload['records'][0]))
        with self.assertRaisesRegex(ValueError,'duplicate'):self.scores(payload)
        payload=self.payload();payload['records'][0]['valid']='False'
        with self.assertRaisesRegex(ValueError,'booleans'):self.scores(payload)

    def test_caps_and_small_budget_are_respected(self):
        scores=self.scores();result=allocate(scores,6,home_fraction=1/3,max_per_cell=2)
        self.assertEqual(result['quotas'],{'home':2,'easy':2,'hard':2})
        with self.assertRaisesRegex(ValueError,'capacity'):allocate(scores,7,max_per_cell=2)

    def test_order_is_deterministic_and_uniform_baseline_ignores_risk(self):
        scores=self.scores()
        self.assertEqual(allocate(scores,20),allocate(list(reversed(scores)),20))
        baseline=allocate(scores,20,strategy='uniform')
        self.assertEqual(baseline['quotas']['easy'],baseline['quotas']['hard'])


def outcome_rows(cohorts=('a','b','c')):
    rows=[]
    for cohort in cohorts:
        for seed in (1,2):
            for method in ('base','candidate'):
                for condition in ('left','right'):
                    for reset in range(4):
                        rows.append({'cohort':cohort,'optimizer_seed':seed,'method':method,
                                     'condition':condition,'reset_seed':reset,'valid':True,
                                     'success':reset< (2 if method=='candidate' else 1)})
    return rows


class EstimandTests(unittest.TestCase):
    def summarize(self,rows=None,cohorts=('a','b','c')):
        return summarize(outcome_rows(cohorts) if rows is None else rows,list(cohorts),[1,2],
                         ['left','right'],'base','candidate',replicates=200)

    def test_three_cohorts_are_not_many_episode_replications(self):
        result=self.summarize()
        self.assertEqual(result['independent_units'],3)
        self.assertEqual(result['mean_difference'],.25)
        self.assertIsNone(result['cohort_bootstrap_interval'])
        self.assertEqual(result['evidence_level'],'DESCRIPTIVE_PILOT')

    def test_more_cohorts_allow_reproducible_approximate_interval_not_novelty_claim(self):
        cohorts=list('abcdef');a=self.summarize(cohorts=cohorts);b=self.summarize(cohorts=cohorts)
        self.assertEqual(a['cohort_bootstrap_interval'],[.25,.25]);self.assertEqual(a,b)
        self.assertFalse(a['novelty_established']);self.assertFalse(a['method_effectiveness_established'])

    def test_missing_cell_refuses(self):
        rows=[r for r in outcome_rows() if not (r['cohort']=='a' and r['method']=='candidate' and r['condition']=='left' and r['optimizer_seed']==1)]
        with self.assertRaisesRegex(ValueError,'incomplete crossed'):self.summarize(rows)

    def test_missing_reset_on_one_side_refuses(self):
        with self.assertRaisesRegex(ValueError,'different attempted'):self.summarize(outcome_rows()[1:])

    def test_same_missing_reset_on_both_sides_refuses_against_registered_membership(self):
        with self.assertRaisesRegex(ValueError,'registered reset set'):
            summarize(outcome_rows(),list('abc'),[1,2],['left','right'],'base','candidate',
                      expected_resets=range(5))

    def test_duplicate_episode_refuses(self):
        rows=outcome_rows()
        with self.assertRaisesRegex(ValueError,'duplicate'):self.summarize(rows+[rows[0]])

    def test_empty_valid_intersection_is_not_zero_effect(self):
        rows=outcome_rows()
        for r in rows:r['valid']=False
        with self.assertRaisesRegex(ValueError,'empty'):self.summarize(rows)


if __name__=='__main__':unittest.main()
