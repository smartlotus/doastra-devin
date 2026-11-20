"""Synthetic outcomes only; verify root dependence and complete registered denominators."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from paired_analysis import analyze,SEEDS

ROOT=Path(__file__).resolve().parents[2]
REG=json.loads((ROOT/'research/b1_fresh_dataset_20261021/MERGED_EVALUATION_REGISTRATION.json').read_text(encoding='utf8'))


def cases():
    rows=[]
    for seed in SEEDS:
        for dose in (30,120):
            for index,root in enumerate(REG['development_roots']):
                success=dose==120 and index<10
                rows.append(dict(phase='development',model_id=f'dose{dose}_seed{seed}',root=root,
                    status='VALID',full_success=success,termination='SUCCESS' if success else 'TIMEOUT',fixture_only=True))
    return rows


class PairedCases(unittest.TestCase):
    def test_identical_seed_outcomes_still_only_twenty_independent_clusters(self):
        value=analyze(REG,cases(),phase='development')
        self.assertEqual(value['registered_cases'],120)
        self.assertEqual(value['independent_root_clusters'],20)
        self.assertEqual(value['paired_difference_mean_over_fixed_seeds_pp'],50)
        self.assertEqual([v['paired_difference_pp'] for v in value['per_seed']],[50,50,50])
        # Each root has three identical seed outcomes. Independent case/seed-cell
        # resampling would incorrectly narrow this interval to roughly37..63.
        self.assertGreaterEqual(value['root_cluster_95CI_pp'][1]-value['root_cluster_95CI_pp'][0],35)
        self.assertFalse(value['optimizer_seed_population_claim'])

    def test_unknown_and_missing_remain_in_the_full_denominator_without_point_CI(self):
        rows=cases();rows[0].update(status='TECHNICAL_UNKNOWN',full_success=None,termination=None);rows.pop()
        value=analyze(REG,rows,phase='development')
        self.assertEqual(value['status'],'INCOMPLETE_REGISTERED_COMPARISON')
        self.assertEqual(value['registered_cases'],120)
        self.assertEqual(len(value['missing_or_technical_cases']),2)
        self.assertIsNone(value['root_cluster_95CI_pp'])
        self.assertIsNone(value['paired_difference_mean_over_fixed_seeds_pp'])
        self.assertEqual(sum(sum(v['status_counts'].values()) for v in value['model_tables']),120)
        self.assertEqual(sum(v['status_counts']['TECHNICAL_UNKNOWN'] for v in value['model_tables']),1)
        self.assertEqual(sum(v['status_counts']['NOT_RUN'] for v in value['model_tables']),1)

    def test_no_results_are_not_zero_success_and_corrupt_labels_refused(self):
        empty=analyze(REG,[],phase='confirmation')
        self.assertEqual(empty['registered_cases'],240);self.assertEqual(empty['independent_root_clusters'],40)
        self.assertEqual(empty['status'],'NOT_EVALUATED')
        self.assertTrue(all(v['full_registered_success_rate'] is None for v in empty['model_tables']))
        zero=cases()
        for row in zero:row.update(full_success=False,termination='TIMEOUT')
        floor=analyze(REG,zero,phase='development')
        self.assertTrue(floor['bootstrap_degenerate'])
        self.assertEqual(floor['root_cluster_95CI_pp'],[0,0])
        self.assertIn('not proof',floor['bootstrap_scope_note'])
        rows=cases();rows[0]['full_success']=True
        with self.assertRaises(ValueError):analyze(REG,rows,phase='development')
        with self.assertRaises(ValueError):analyze(REG,cases()+[cases()[0]],phase='development')


if __name__=='__main__':unittest.main()
