"""Validation routing must keep ties and reject unstable or mismatched endpoints."""
from copy import deepcopy
import unittest

from research.ab_a.a04_analysis import analyze, assess_scores, canonical
from research.ab_a.a04_pair_data import FEATURE_FIELDS, FEATURE_SCHEMA


class A04AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.rule = dict(threshold_grid=[round(-1+.1*i, 1) for i in range(21)],
            minimum_nonzero_fit_labels=1, minimum_nonzero_validation_labels=1,
            maximum_validation_action_disagreement_fraction=.25)

    def test_threshold_uses_both_seeds_and_largest_tie_with_no_test_inputs(self):
        result = assess_scores([-1, 1, 0, 0], [[-.8, .8, .1, .1], [-.7, .7, .1, .1]], self.rule)
        self.assertEqual(result['threshold'], .6)
        self.assertTrue(result['stable'])
        self.assertEqual(result['seed_paired_validation_gain'], [.25, .25])

    def test_all_ties_and_reversed_predictions_do_not_admit_a05(self):
        ties = assess_scores([0, 0], [[0, 0], [0, 0]], self.rule)
        self.assertFalse(ties['stable'])
        unstable = assess_scores([-1, 1], [[-.8, .8], [.8, -.8]], self.rule)
        self.assertFalse(unstable['stable'])
        with self.assertRaises(ValueError):
            assess_scores([-1, 1], [[0], [0, 1]], self.rule)

    def test_complete_endpoints_require_exact_validation_cut_ids_and_targets(self):
        slots = [dict(cut_id=f'cut{i}',root_id=f'root{i}',head=6101) for i in range(4)]
        spec = dict(run_id='fixed',mode='PAIR_COLLECTION_AND_FIT',slots=slots,active_seconds=30,
            roots=[dict(root_id=f'root{i}') for i in range(4)],source_hashes={'6101':'a'*64},
            training=dict(fit_roots=['root0','root1'],validation_roots=['root2','root3'],seeds=[1961,1962]),
            signal_assessment=self.rule)
        spec['binding']=canonical(spec)
        rows=[]
        for slot,label in zip(slots,[-1,1,-1,1],strict=True):
            rows.append(dict(slot=slot,label=label,features=[0]*len(FEATURE_FIELDS),missing_reasons=[],
                cut_identity=dict(slot=slot,source_sha256='a'*64),branches={action:dict(committed=True,
                    status='SUCCESS' if succeeded else 'VALID_POLICY_FAILURE',full_success=succeeded)
                    for action,succeeded in (('continue',label<0),('replace',label>0))}))
        labels=dict(run_id='fixed',binding=spec['binding'],feature_schema=FEATURE_SCHEMA,feature_fields=FEATURE_FIELDS,rows=rows)
        training=dict(status='A04_FIT_COMPLETE_PENDING_VALIDATION',optimizer_updates=2000,endpoints=[
            dict(seed=seed,checkpoint=dict(updates=1000),validation=[dict(cut_id='cut2',target=-1,score=-.8),
                dict(cut_id='cut3',target=1,score=.8)]) for seed in (1961,1962)])
        archive=dict(name='fixed.tar.gz',bytes=1,sha256='c'*64,file_id='provider',provider_readback='FULL_BYTE_SHA256_PASS')
        result=dict(run_id='fixed',binding=spec['binding'],automatic_replay=False,status=training['status'],
            pair_labels=labels,counts=dict(counts=dict(optimizer_updates=2000)),active_seconds=1,training=training)
        accepted=dict(result=result,status=result['status'],archive=archive,automatic_replay=False,
            compute=dict(run_id='fixed',provider_status='COMPLETE',version=1,
                         archive={key:archive[key] for key in ('name','bytes','sha256')}))
        self.assertEqual(analyze(dict(spec=spec),accepted)['status'],'A04_STABLE_SIGNAL_PREPARE_A05_BASELINES')
        for field,value in (('target',1),('cut_id','train-cut')):
            bad=deepcopy(accepted);bad['result']['training']['endpoints'][0]['validation'][0][field]=value
            with self.assertRaisesRegex(ValueError,'held-out'):
                analyze(dict(spec=spec),bad)

    def test_accepted_no_fit_keeps_missing_slot_and_does_not_require_checkpoints(self):
        slots = [dict(cut_id='a', root_id='train', head=6101), dict(cut_id='b', root_id='validate', head=6102)]
        spec = dict(run_id='fixed', mode='PAIR_COLLECTION_AND_FIT', slots=slots,
            roots=[dict(root_id='train'), dict(root_id='validate')], source_hashes={'6101':'a'*64, '6102':'b'*64},
            training=dict(fit_roots=['train'], validation_roots=['validate']))
        spec['binding'] = canonical(spec)
        rows = [dict(slot=slots[0], features=[0]*len(FEATURE_FIELDS), label=0,
            cut_identity=dict(slot=slots[0], source_sha256='a'*64), missing_reasons=[], branches={
                action:dict(committed=True,status='VALID_POLICY_FAILURE',full_success=False) for action in ('continue','replace')}),
            dict(slot=slots[1], label=None, features=None, cut_identity=None, missing_reasons=['CUT_NOT_REACHED'])]
        labels = dict(run_id='fixed', binding=spec['binding'], feature_schema=FEATURE_SCHEMA,
            feature_fields=FEATURE_FIELDS, rows=rows)
        archive = dict(name='fixed.tar.gz', bytes=1, sha256='c'*64,file_id='provider',provider_readback='FULL_BYTE_SHA256_PASS')
        result = dict(run_id='fixed', binding=spec['binding'], automatic_replay=False, status='INCONCLUSIVE',
            pair_labels=labels, counts=dict(counts=dict(optimizer_updates=0)),active_seconds=1,
            training=dict(status='INCONCLUSIVE',optimizer_updates=0,endpoints=[],reason='ONLY_TIES'))
        accepted = dict(result=result, status='INCONCLUSIVE', archive=archive, automatic_replay=False,
            compute=dict(run_id='fixed', provider_status='COMPLETE',version=1,
                         archive={key:archive[key] for key in ('name','bytes','sha256')}))
        analyzed = analyze(dict(spec=spec),accepted)
        self.assertEqual(analyzed['status'],'A04_INCONCLUSIVE')
        self.assertEqual(analyzed['planned_slots'],2)
        self.assertEqual(analyzed['labels'],{'-1':0,'0':1,'1':0,'None':1})
        bad=deepcopy(accepted);bad['archive']['provider_readback']='METADATA_ONLY'
        with self.assertRaises(ValueError):analyze(dict(spec=spec),bad)


if __name__ == '__main__':
    unittest.main()
