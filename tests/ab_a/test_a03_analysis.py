"""Synthetic complete-denominator tests without provider/model/archive access."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.ab_a import a03_analysis as analysis


def contract_fixture():
    roots = [dict(root_id=f'r{i:02}', reset_seed=1000+i, condition='home') for i in range(24)]
    units = []
    for root in roots:
        for head in analysis.HEADS:
            for arm in analysis.ARMS:
                units.append(dict(unit_id=f"{root['root_id']}_{head}_{arm}", root_id=root['root_id'],
                    head=head, arm=arm, query_seed=10, shadow_seed=20, lag_seed=30, order=len(units)))
    value = dict(roots=roots, units=units, head_pins={}, processor_pins={}, modules={}, runtime={},
        max_controls=1000, forbidden_root_sha256=[], scientific_gate=dict(
            require_complete_matrix=True, require_all_shadow_pairs_equal=True,
            minimum_signal='At least one source has both successes and failures under H6 and a paired H6 success/H1 failure; inspect chunk/selection trajectories against TE,RDE,PACE before spending on paired training cuts',
            failure_disposition='INCONCLUSIVE or STOP_CANDIDATE'))
    value['contract_id'] = analysis.canonical(value)
    return value


def acceptance_fixture(contract, shard):
    roots = [dict(**root, physical_root_sha256=analysis.canonical(['physical', root['root_id']]),
        initial_observation_sha256=analysis.canonical(['obs', root['root_id']]),
        initial_rgb_sha256={camera: analysis.canonical([camera, root['root_id']]) for camera in ('cam_top', 'cam_side')},
        initial_success=False) for root in contract['roots']]
    subset = {r['root_id'] for r in roots[(shard-1)*6:shard*6]}
    rows = []
    for unit in contract['units']:
        if unit['root_id'] not in subset:
            continue
        success = unit['root_id'] == 'r00' and unit['arm'] in ('H6', 'H6_shadow')
        rows.append(dict(**unit, status='SUCCESS' if success else 'VALID_POLICY_FAILURE',
            controls=1, policy_queries=1, shadow_queries=int(unit['arm'] == 'H6_shadow'), full_success=success,
            first_success_control=1 if success else None,
            termination_reason='success' if success else 'horizon',
            active_trace_sha256=analysis.canonical([unit['root_id'], unit['head'], 'H6' if unit['arm'] == 'H6_shadow' else unit['arm']]),
            physical_root_sha256=analysis.canonical(['physical', unit['root_id']]),
            component_events=dict(continue_old=0, replace=0, forced=1, shadow=int(unit['arm'] == 'H6_shadow'), invalid=0)))
    parity = [dict(root_id=r['root_id'], head=r['head'], equal=True,
        h6_active_sha256=r['active_trace_sha256'], shadow_active_sha256=r['active_trace_sha256'])
        for r in rows if r['arm'] == 'H6']
    run_id = f'ab_a_a03_mechanism_20261111_{shard:03}'
    result = dict(run_id=run_id, binding='bound', contract_id=contract['contract_id'], shard=shard,
        status='A03_MECHANISM_SHARD_COMPUTED', automatic_replay=False, episodes=rows, roots=roots,
        source_hashes=dict(heads={}, processors={}, modules={}, runtime={}), shadow_parity=parity,
        counts=dict(run_id=run_id, binding='bound', pending=None,
                    counts=dict(controls=72, physics_steps=3600, active_queries=72)))
    archive = dict(name=f'shard{shard}.tar.gz', bytes=123, sha256='a'*64,
                   file_id=f'file{shard}', provider_readback='FULL_BYTE_SHA256_PASS')
    compute = dict(run_id=run_id, provider_status='COMPLETE', version=1, source_sha256='b'*64,
                   archive={key: archive[key] for key in ('name', 'bytes', 'sha256')})
    return dict(status=result['status'], result=result, archive=archive, compute=compute, automatic_replay=False)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.contract = contract_fixture()
        self.acceptances = [acceptance_fixture(self.contract, i) for i in range(1, 5)]

    def test_incomplete_prefix_keeps_full_288_and_both_head_denominators(self):
        result = analysis.analyze(self.contract, self.acceptances[:1])
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertEqual(result['matrix']['planned'], 288)
        self.assertEqual(result['matrix']['statuses']['NOT_RUN'], 216)
        self.assertEqual([r['planned'] for r in result['heads']], [144, 144])
        self.assertTrue(all(r['planned'] == 24 for r in result['head_arms']))
        self.assertEqual(result['gate']['disposition'], 'INCOMPLETE')

    def test_all_four_describe_signal_without_admitting_a04_or_causal_claim(self):
        result = analysis.analyze(self.contract, self.acceptances)
        self.assertEqual(result['status'], 'COMPLETE_DESCRIPTIVE')
        self.assertEqual(result['matrix']['successes'], 4)
        self.assertTrue(all(r['counts']['h6_rescue'] == 1 for r in result['h6_h1_pairs']))
        self.assertTrue(all(r['status'] == 'EQUAL' for r in result['shadow_pairs']))
        self.assertEqual(result['gate']['disposition'], 'NECESSARY_SIGNAL_PRESENT_TRAJECTORY_REVIEW_REQUIRED')
        self.assertFalse(result['gate']['a04_admitted'])
        self.assertIn('not a causal effect', result['interpretation'])
        self.assertEqual(result['gate']['frozen_scientific_gate'], self.contract['scientific_gate'])
        self.assertLess(len(json.dumps(result).encode()), 256*1024)

    def test_unknown_controls_are_not_zero_and_reserved_ledger_remains_separate(self):
        accepted = deepcopy(self.acceptances[0])
        unknown = next(r for r in accepted['result']['episodes'] if r['arm'] == 'TE')
        unknown.update(status='TECHNICAL_UNKNOWN', controls=None, policy_queries=1,
                       shadow_queries=None, full_success=None, component_events=None)
        accepted['status'] = accepted['result']['status'] = 'A03_MECHANISM_SHARD_INCOMPLETE'
        accepted['result']['counts']['pending'] = unknown['unit_id']+':0:native'
        result = analysis.analyze(self.contract, [accepted])
        self.assertEqual(result['matrix']['statuses']['TECHNICAL_UNKNOWN'], 1)
        costs = result['matrix']['committed_episode_cost_subtotals']['controls']
        self.assertEqual(costs, dict(known_total=71, units_with_unknown_cost=1))
        self.assertEqual(result['matrix']['committed_episode_cost_subtotals']['policy_queries'],
                         dict(known_total=71, units_with_unknown_cost=1))
        ledger = result['shard_reserved_or_charged_budget_ledgers'][0]['counts']
        self.assertEqual(ledger['counts']['controls'], 72)
        self.assertEqual(ledger['pending'], unknown['unit_id']+':0:native')

    def test_duplicate_shard_is_rejected_instead_of_double_counted(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            analysis.analyze(self.contract, [self.acceptances[0], self.acceptances[0]])

    def test_cross_shard_pixel_drift_is_rejected_even_for_unassigned_root(self):
        changed = deepcopy(self.acceptances[1])
        changed['result']['roots'][0]['initial_rgb_sha256']['cam_top'] = 'c'*64
        with self.assertRaisesRegex(ValueError, 'Cross-shard'):
            analysis.analyze(self.contract, [self.acceptances[0], changed])

    def test_source_drift_and_unaccepted_results_are_rejected(self):
        changed = deepcopy(self.acceptances[0])
        changed['result']['source_hashes']['heads'] = {'different': True}
        with self.assertRaisesRegex(ValueError, 'source hashes'):
            analysis.analyze(self.contract, [changed])
        changed = deepcopy(self.acceptances[0])
        changed['archive']['provider_readback'] = 'METADATA_ONLY'
        with self.assertRaisesRegex(ValueError, 'Drive acceptance'):
            analysis.analyze(self.contract, [changed])

    def test_unit_reordering_and_contract_tamper_are_rejected(self):
        changed = deepcopy(self.acceptances[0])
        changed['result']['episodes'].reverse()
        with self.assertRaisesRegex(ValueError, 'order'):
            analysis.analyze(self.contract, [changed])
        self.contract['max_controls'] = 999
        with self.assertRaisesRegex(ValueError, 'digest'):
            analysis.analyze(self.contract, [])

    def test_shadow_contamination_blocks_numeric_gate(self):
        changed = deepcopy(self.acceptances)
        row = next(r for r in changed[0]['result']['episodes'] if r['arm'] == 'H6_shadow')
        row['active_trace_sha256'] = 'c'*64
        declared = next(p for p in changed[0]['result']['shadow_parity'] if
                        p['root_id'] == row['root_id'] and p['head'] == row['head'])
        declared.update(equal=False, shadow_active_sha256='c'*64)
        result = analysis.analyze(self.contract, changed)
        self.assertEqual(result['gate']['disposition'], 'SHADOW_CONTAMINATION_REQUIRES_DIAGNOSIS')

    def test_cli_only_reads_compacts_and_writes_new_bounded_json(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            contract = root/'contract.json'
            acceptance = root/'accepted.json'
            output = root/'analysis.json'
            contract.write_text(json.dumps(self.contract), encoding='utf8')
            self.acceptances[0]['result']['long_metadata'] = [dict(value='12345678') for _ in range(9000)]
            acceptance.write_text(json.dumps(self.acceptances[0], indent=2), encoding='utf8')
            self.assertGreater(acceptance.stat().st_size, 256*1024)
            self.assertEqual(analysis.main([str(contract), '--acceptance', str(acceptance), '--output', str(output)]), 0)
            self.assertEqual(json.loads(output.read_bytes())['matrix']['planned'], 288)
            with self.assertRaises(FileExistsError):
                analysis.main([str(contract), '--output', str(output)])


if __name__ == '__main__':
    unittest.main()
