"""N9 spatial response contract tests.

Three things are under test, and none of them is the rollout: the batched and single-environment
rollout paths are the ones N9 inherits and they already have their own suite. What is new here is

  * the matrix - 13 conditions, 6 checkpoints, 78 cells, 7,800 episodes, in metres not millimetres,
    and a config that cannot be quietly widened, narrowed or relabelled;
  * the identity - a job key that carries the geometry, the processors and the code, so a condition id
    reused with a different offset cannot collide with committed evidence;
  * the estimands - marginal, paired, directional-mean and block-bootstrap behaviour on synthetic
    records whose answers are written here as literals, not recomputed from the code under test.

No policy is loaded and no GPU is touched: the cell-level tests hand the evaluator a five-file
synthetic checkpoint, which is enough to reach the identity, batch-table and budget refusals that run
before a model would be loaded.
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

import n9_spatial_eval as n9                     # noqa: E402
import n9_spatial_report as n9r                  # noqa: E402
from spatial.core import digest, file_hash, inside, write_json  # noqa: E402

CONFIG = n9.validate(n9.read_json(n9.CONFIG))
PROCESSORS = {'model.safetensors': 'a' * 64, 'policy_preprocessor.json': 'b' * 64,
              'policy_postprocessor.json': 'c' * 64, 'config.json': 'd' * 64}


def synthetic_checkpoint(root: Path, step: int = 2) -> str:
    """A checkpoint directory satisfying the receipt contract: five small files, no 3 GB model."""
    path = root / 'ckpt' / f'step_{step:06d}'
    path.mkdir(parents=True)
    files = {}
    for name in ('config.json', 'model.safetensors', 'training_state.pt',
                 'policy_preprocessor.json', 'policy_postprocessor.json'):
        (path / name).write_bytes((name + ' body').encode('utf-8'))
        files[name] = file_hash(path / name)
    (path / 'checkpoint.json').write_text(
        json.dumps({'step': step, 'identity_hash': digest({'fixture': path.name}), 'files': files}),
        encoding='utf-8')
    return path.relative_to(ROOT).as_posix()


def cell_fixture(tmp: Path, count: int = 2, batch: int = 2, code=None):
    """A one-model config over that checkpoint, plus the identity the runner itself would freeze.

    The code identity has to be the live one: `evaluate_cell` re-derives it from the source tree, so a
    fixture that invented a code string would trip its own identity check before the check under test.
    """
    checkpoint = synthetic_checkpoint(tmp)
    config = dict(CONFIG, models=[{'id': 'm', 'mode': 'diffusion', 'policy': 'diffusion',
                                   'optimizer_seed': 4301, 'updates': 4000, 'batch': batch,
                                   'checkpoint': checkpoint}],
                  conditions=[n9.condition_of(CONFIG, 'home')],
                  evaluation=dict(CONFIG['evaluation'], seed_base=91000, count_per_cell=count))
    cell = {'id': 'eval9_m_home', 'model_id': 'm', 'condition_id': 'home'}
    frozen = n9.cell_identity(
        config, cell, config['models'][0], n9.condition_of(CONFIG, 'home'),
        {'processors': n9.processor_hashes(inside(ROOT, checkpoint)), 'seed_base': 91000,
         'count': count, 'code': code if code is not None else n9.code_fingerprint()})
    return config, cell, frozen


def fixture_cells(config, valid=None, success=None):
    """Synthetic per-cell records built from two seed-index predicates."""
    out = {}
    for cell in n9.matrix(config):
        seeds = list(range(config['evaluation']['seed_base'],
                           config['evaluation']['seed_base'] + config['evaluation']['count_per_cell']))
        episodes = {}
        for index, seed in enumerate(seeds):
            ok = True if valid is None else valid(cell['condition_id'], index)
            hit = False if success is None else success(cell['condition_id'], index)
            episodes[seed] = {'success': bool(hit and ok), 'valid': bool(ok), 'steps': 500,
                              'timeout': not hit, 'final_dxy': 0.01 if hit else 0.2,
                              'final_yaw_error_deg': 1.0 if hit else 40.0, 'key': digest(seed)}
        out[cell['condition_id']] = {
            'cell': cell['id'], 'model_id': cell['model_id'], 'condition_id': cell['condition_id'],
            'kind': n9r.kind_of(config, cell['condition_id']), 'gate': 'PASS',
            'attempted': len(seeds),
            'valid': sum(1 for row in episodes.values() if row['valid']),
            'successes': sum(1 for row in episodes.values() if row['valid'] and row['success']),
            'excluded': [seed for seed, row in episodes.items() if not row['valid']],
            'errors': [], 'unexpected': [], 'episodes': episodes,
            'elapsed_s': 1.0, 'jobs_hash': 'x', 'checkpoint': 'runs/x'}
    return out


class MatrixContractTests(unittest.TestCase):
    def test_the_matrix_is_the_frozen_one(self):
        cells = n9.matrix(CONFIG)
        self.assertEqual(len(cells), 78)
        self.assertEqual(len({cell['id'] for cell in cells}), 78)
        self.assertEqual(len({cell['model_id'] for cell in cells}), 6)
        self.assertEqual(len({cell['condition_id'] for cell in cells}), 13)
        self.assertEqual(CONFIG['evaluation']['num_cells'], len(cells))
        self.assertEqual(CONFIG['evaluation']['num_episodes'], 7800)
        self.assertEqual(len(cells) * CONFIG['evaluation']['count_per_cell'], 7800)

    def test_home_anchors_come_first_and_every_model_appears_once_per_condition(self):
        cells = n9.matrix(CONFIG)
        self.assertEqual([cell['condition_id'] for cell in cells[:6]], ['home'] * 6)
        self.assertEqual([cell['model_id'] for cell in cells[:6]],
                         ['act_d24_3101', 'act_d24_3102', 'diffusion_d24_4301', 'diffusion_d24_4302',
                          'diffusion_d24_4303', 'diffusion_d24_4304'])
        order = [cell['condition_id'] for cell in cells]
        self.assertEqual(order[6:12], ['joint_x_m020'] * 6)
        self.assertEqual(len(order), len(set(order)) * len(set(cell['model_id'] for cell in cells)))

    def test_the_design_draft_is_not_launchable_and_the_runner_says_so(self):
        draft = json.loads((ROOT / 'plans/20260921_n9_spatial_design/'
                            'EXPERIMENT_MATRIX_DRAFT.json').read_text(encoding='utf-8'))
        self.assertEqual(draft['status'], n9.UNLAUNCHABLE)
        self.assertFalse(draft['launch_authorized'])
        self.assertEqual(draft['evaluation']['num_cells'], 78)
        self.assertEqual(draft['evaluation']['num_episodes'], 7800)
        with self.assertRaises(ValueError) as caught:
            n9.validate(draft)
        self.assertIn(n9.UNLAUNCHABLE, str(caught.exception),
                      'the draft must be refused by name, not merely fail some other check')
        executable_draft = copy.deepcopy(draft)
        executable_draft['status'] = 'PENDING_PREFLIGHT'
        with self.assertRaises(ValueError) as caught:
            n9.validate(executable_draft)
        self.assertIn('N9 configuration is not the frozen design', str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            n9.validate(dict(draft, schema=n9.SCHEMA, status=n9.UNLAUNCHABLE))
        self.assertIn(n9.UNLAUNCHABLE, str(caught.exception))

    def test_millimetre_metres_are_not_confused(self):
        self.assertEqual(n9.millimetres([0.02, -0.01]), [20.0, -10.0])
        self.assertEqual(n9.millimetres(CONFIG['conditions'][1]['delta']), [-20.0, 0.0])
        for row in CONFIG['conditions']:
            self.assertLessEqual(max(abs(value) for value in row['delta']), 0.02,
                                 'the design stops at 20 mm; a 40 mm grid is a later study')
        for name, radius in (('joint_x_p020', 20.0), ('joint_y_m010', 10.0),
                             ('target_x_m020', 20.0), ('home', 0.0)):
            condition = n9.condition_of(CONFIG, name)
            self.assertEqual(max(abs(value) for value in n9.millimetres(condition['delta'])), radius)
            self.assertEqual(max(abs(value) for value in condition['delta']), radius / 1000.0)

    def test_a_config_that_widens_narrows_or_lies_about_the_matrix_is_refused(self):
        mutations = {
            'a dropped condition': lambda c: c.update(conditions=c['conditions'][:-1]),
            'a seventh model': lambda c: c.update(models=c['models'] + [dict(
                c['models'][0], id='extra', checkpoint='runs/extra/checkpoints/step_001000')]),
            'ninety-nine resets': lambda c: c['evaluation'].update(count_per_cell=99),
            'a batched ACT': lambda c: c['models'][0].update(batch=10),
            'a serial Diffusion': lambda c: c['models'][2].update(batch=1),
            'a reused checkpoint': lambda c: c['models'][1].update(
                checkpoint=c['models'][0]['checkpoint']),
            'a lying cell count': lambda c: c['evaluation'].update(num_cells=79),
            'a rehearsal on the formal window': lambda c: c['rehearsal'].update(
                seed_base=CONFIG['evaluation']['seed_base']),
            'a zero cell cap': lambda c: c['budget'].update(cell_active_hours_cap=0),
            'a cap that cannot hold the estimate': lambda c: c['budget'].update(
                cell_active_hours_cap=0.1),
            'two gpu workers': lambda c: c['budget'].update(gpu_workers=2),
            'an unregistered predicate': lambda c: c['evaluation']['success_predicate'].update(
                distance_m=0.02),
            'a target object of its own': lambda c: c['conditions'][9].update(kind='joint'),
            'an evaluation window above the step limit': lambda c: c['evaluation'].update(
                max_steps=1001),
        }
        for name, mutate in mutations.items():
            mutated = copy.deepcopy(CONFIG)
            mutate(mutated)
            with self.assertRaises(ValueError, msg=f'{name} was accepted') as caught:
                n9.validate(mutated)
            self.assertIn('N9 configuration is not the frozen design', str(caught.exception))

    def test_a_condition_geometry_disagreeing_with_the_shared_catalog_is_refused(self):
        mutated = copy.deepcopy(CONFIG)
        mutated['conditions'][1]['delta'] = [0.03, 0.0]
        with self.assertRaises(ValueError) as caught:
            n9.validate(mutated)
        self.assertIn('disagrees with the catalog', str(caught.exception))
        mutated = copy.deepcopy(CONFIG)
        mutated['conditions'][1]['kind'] = 'target'
        with self.assertRaises(ValueError) as caught:
            n9.validate(mutated)
        self.assertIn('kind', str(caught.exception))


class IdentityTests(unittest.TestCase):
    def identity(self, **overrides):
        base = {'protocol': n9.PROTOCOL, 'cell': 'eval9_x', 'model_id': 'act_d24_3101',
                'mode': 'act_a0', 'checkpoint': CONFIG['models'][0]['checkpoint'],
                'processors': dict(PROCESSORS), 'seed_base': 91000, 'count': 4, 'max_steps': 1000,
                'batch': 1, 'evaluator': n9.EVALUATOR_ACT, 'code': 'code-a',
                'inference_seed_rule': 'x', 'condition': n9.condition_of(CONFIG, 'joint_x_p020')}
        return dict(base, **overrides)

    def test_the_key_carries_the_geometry_not_just_the_label(self):
        shifted = self.identity()
        keys = [job['key'] for job in n9.cell_jobs(shifted, 'act_a0')]
        self.assertEqual(len(set(keys)), len(keys))
        wider = self.identity(condition={'id': 'joint_x_p020', 'kind': 'joint', 'delta': [0.05, 0.0]})
        self.assertNotEqual(keys, [job['key'] for job in n9.cell_jobs(wider, 'act_a0')],
                            'a reused condition id with a different offset must not collide')
        other_id = self.identity(condition=n9.condition_of(CONFIG, 'joint_x_p010'))
        self.assertNotEqual(keys, [job['key'] for job in n9.cell_jobs(other_id, 'act_a0')])

    def test_code_processor_step_and_window_identity_all_reach_the_key(self):
        base = [job['key'] for job in n9.cell_jobs(self.identity(), 'act_a0')]
        for label, mutate in (
                ('code', lambda identity: identity.update(code='code-b')),
                ('weights', lambda identity: identity['processors'].update(
                    {'model.safetensors': 'e' * 64})),
                ('preprocessor', lambda identity: identity['processors'].update(
                    {'policy_preprocessor.json': 'f' * 64})),
                ('step limit', lambda identity: identity.update(max_steps=999)),
                ('reset window', lambda identity: identity.update(seed_base=92000)),
                ('evaluator', lambda identity: identity.update(evaluator='other-v1')),
                ('protocol', lambda identity: identity.update(protocol='other-protocol')),
        ):
            identity = self.identity()
            mutate(identity)
            self.assertNotEqual(base, [job['key'] for job in n9.cell_jobs(identity, 'act_a0')],
                                f'{label} must change the job identity')

    def test_a_job_carries_the_metadata_the_shared_verifier_compares(self):
        identity = self.identity()
        job = n9.cell_jobs(identity, 'act_a0')[0]
        for field in ('variant', 'condition', 'seed', 'repeat', 'key', 'inference_seed'):
            self.assertIn(field, job)
        self.assertEqual(job['condition'], identity['condition'])
        self.assertEqual(job['inference_seed'], 1000000 + job['seed'])
        self.assertEqual(job['checkpoint_hash'], PROCESSORS['model.safetensors'])


class BatchPlanTests(unittest.TestCase):
    def identity(self, count=100, seed_base=91000):
        return {'protocol': n9.PROTOCOL, 'cell': 'c', 'model_id': 'm', 'mode': 'diffusion',
                'checkpoint': 'runs/x', 'processors': dict(PROCESSORS), 'seed_base': seed_base,
                'count': count, 'max_steps': 1000, 'batch': 10,
                'evaluator': n9.EVALUATOR_DIFFUSION, 'code': 'code', 'inference_seed_rule': 'x',
                'condition': n9.condition_of(CONFIG, 'home')}

    def test_groups_are_ten_contiguous_resets_with_stable_slots(self):
        jobs = n9.cell_jobs(self.identity(), 'diffusion')
        plan = n9.batch_plan(jobs, 10)
        self.assertEqual(len(plan), 10)
        self.assertEqual([group['batch'] for group in plan], list(range(1, 11)))
        self.assertTrue(all(len(group['slots']) == 10 for group in plan))
        self.assertEqual([slot['seed'] for slot in plan[0]['slots']], list(range(91000, 91010)))
        self.assertEqual([slot['seed'] for slot in plan[9]['slots']], list(range(91090, 91100)))
        self.assertEqual([slot['slot'] for slot in plan[1]['slots']], list(range(10)))
        self.assertEqual({slot['key'] for group in plan for slot in group['slots']},
                         {job['key'] for job in jobs})

    def test_the_batch_table_is_refused_when_it_no_longer_matches_the_plan(self):
        """An earlier partial cell must not be re-planned, because re-planning means re-packing."""
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            run = Path(tmp) / 'runs' / 'n9_fixture'
            run.mkdir(parents=True)
            config, cell, frozen = cell_fixture(Path(tmp), count=4)
            jobs = n9.cell_jobs(frozen, 'diffusion')
            directory = run / cell['id']
            directory.mkdir(parents=True)
            write_json(directory / 'manifest.json', frozen)
            write_json(directory / 'jobs.json', jobs)
            write_json(directory / 'batches.json', n9.batch_plan(jobs, 2)[:-1])
            with self.assertRaises(ValueError) as caught:
                n9.evaluate_cell(run, cell, config)
            self.assertIn('batches.json no longer matches the frozen plan', str(caught.exception))

    def test_a_changed_checkpoint_is_refused_as_identity_drift(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            run = Path(tmp) / 'runs' / 'n9_fixture'
            directory = run / 'eval9_m_home'
            directory.mkdir(parents=True)
            config, cell, frozen = cell_fixture(Path(tmp), count=2)
            write_json(directory / 'manifest.json', dict(frozen, code='some-other-code'))
            with self.assertRaises(ValueError) as caught:
                n9.evaluate_cell(run, cell, config)
            self.assertIn('cell identity drift', str(caught.exception))

    def test_the_budget_is_spent_before_any_model_is_loaded(self):
        """The ordering that makes a resume safe: a paused matrix cannot spend a fresh budget simply
        by being started, and it reaches this refusal without a GPU."""
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            run = Path(tmp) / 'runs' / 'n9_fixture'
            directory = run / 'eval9_m_home'
            directory.mkdir(parents=True)
            config, cell, frozen = cell_fixture(Path(tmp), count=2)
            jobs = n9.cell_jobs(frozen, 'diffusion')
            write_json(directory / 'manifest.json', frozen)
            write_json(directory / 'jobs.json', jobs)
            write_json(directory / 'batches.json', n9.batch_plan(jobs, 2))
            write_json(directory / 'elapsed.json', {'seconds': 99999.0})
            with self.assertRaises(n9.batched.Paused) as caught:
                n9.evaluate_cell(run, cell, config)
            self.assertIn('budget', str(caught.exception).lower())


class RefusalTests(unittest.TestCase):
    def test_only_runs_under_a_registered_n9_path_is_formal(self):
        self.assertTrue(str(n9.formal_run('runs/n9_spatial_response_test')).endswith(
            'n9_spatial_response_test'))
        for path in ('runs/research_campaign_20260910', 'runs/n8b_replicate_1000u_b10', '.runtime/x'):
            with self.assertRaises(ValueError, msg=path):
                n9.formal_run(path)
        with self.assertRaises(ValueError):
            n9.formal_run('runs/n9_spatial_response_x/../../configs')

    def test_an_unfrozen_matrix_and_a_tampered_freeze_are_both_refused(self):
        with self.assertRaises(n9.Blocked):
            n9.require_frozen(ROOT / 'runs' / 'n9_spatial_response_not_frozen', CONFIG)
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            run = Path(tmp) / 'runs' / 'n9_spatial_response_tampered'
            run.mkdir(parents=True)
            with self.assertRaises(ValueError):
                n9.formal_run(run.relative_to(ROOT).as_posix())

    def test_a_rehearsal_may_not_be_widened(self):
        view = n9.rehearsal_view(CONFIG)
        self.assertEqual(len(n9.matrix(view)), 4)
        self.assertEqual(view['evaluation']['num_episodes'], 40)
        self.assertEqual(sorted({cell['condition_id'] for cell in n9.matrix(view)}),
                         ['home', 'joint_x_p020'])
        self.assertEqual(sorted({cell['model_id'] for cell in n9.matrix(view)}),
                         ['act_d24_3101', 'diffusion_d24_4301'])
        self.assertEqual(view['evaluation']['seed_base'], CONFIG['rehearsal']['seed_base'])
        for widen in (lambda w: w['rehearsal'].update(models=['act_d24_3101', 'act_d24_3102',
                                                             'diffusion_d24_4301']),
                      lambda w: w['rehearsal']['conditions'].append('joint_y_p020')):
            wider = copy.deepcopy(CONFIG)
            widen(wider)
            with self.assertRaises(n9.Blocked):
                n9.rehearsal_view(wider)

    def test_a_launch_without_the_operator_flag_is_refused(self):
        """`--launch` with no confirmation must refuse before it looks at a run directory at all."""
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            config_path = Path(tmp) / 'n9.json'
            config_path.write_text(json.dumps(CONFIG), encoding='utf-8')
            self.assertEqual(n9.main(['--launch', '--run', 'runs/n9_spatial_response_x',
                                      '--config', str(config_path)]), n9.EXIT_FAILED)
            self.assertEqual(n9.main(['--launch', '--rehearsal', '--run',
                                      'runs/n9_spatial_response_x', '--config', str(config_path)]),
                             n9.EXIT_FAILED)


class EstimandTests(unittest.TestCase):
    """Synthetic records with hand-written answers: an interval nobody can check is decoration."""

    def setUp(self):
        self.config = dict(CONFIG, evaluation=dict(CONFIG['evaluation'], count_per_cell=10))
        self.base = CONFIG['evaluation']['seed_base']

    def cells(self, valid=None, success=None):
        return fixture_cells(self.config, valid=valid, success=success)

    def test_initial_success_exclusions_are_reported_not_swallowed(self):
        cells = self.cells(lambda condition, index: index not in (0, 1),
                           lambda condition, index: index == 5)
        row = n9r.marginal(cells['home'])
        self.assertEqual((row['attempted'], row['valid'], row['successes']), (10, 8, 1))
        self.assertEqual(row['excluded_initial_success'], 2)
        self.assertEqual(row['excluded_reset_seeds'], f'{self.base} {self.base + 1}')
        self.assertAlmostEqual(row['marginal_rate'], 1 / 8)
        self.assertLess(row['wilson_lo'], row['marginal_rate'])
        self.assertGreater(row['wilson_hi'], row['marginal_rate'])
        self.assertGreater(row['technical_failures'], -1)

    def test_paired_estimand_uses_the_intersection_and_shows_both_denominators(self):
        """Home loses reset 0, shifted loses reset 1; the shifted cell wins two of the eight both can
        see, so the paired estimate is 2/8 while each marginal keeps its own denominator."""
        cells = self.cells(lambda condition, index: index != (0 if condition == 'home' else 1),
                           lambda condition, index: index in (5, 6) and condition != 'home')
        contrast = n9r.paired(cells['home'], cells['joint_x_p020'])
        self.assertEqual(contrast['pairs'], 8)
        self.assertEqual((contrast['gain'], contrast['loss']), (2, 0))
        self.assertAlmostEqual(contrast['risk_difference'], 0.25)
        self.assertEqual(contrast['home_denominator'], 9)
        self.assertEqual(contrast['shifted_denominator'], 9)
        self.assertEqual(contrast['both_present'], 10)
        self.assertEqual(contrast['excluded_in_home'], [self.base])
        self.assertEqual(contrast['excluded_in_shifted'], [self.base + 1])
        self.assertEqual(contrast['home_only_in_valid'], [])

    def test_zero_success_and_all_success_cells_stay_well_defined(self):
        cells = self.cells(None, lambda condition, index: False)
        contrast = n9r.paired(cells['home'], cells['joint_x_p020'])
        self.assertEqual((contrast['pairs'], contrast['gain'], contrast['loss'],
                          contrast['risk_difference']), (10, 0, 0, 0.0))
        self.assertFalse(contrast['undefined'])
        cells = self.cells(None, lambda condition, index: True)
        contrast = n9r.paired(cells['home'], cells['joint_x_p020'])
        self.assertEqual((contrast['gain'], contrast['loss'], contrast['risk_difference']),
                         (0, 0, 0.0))
        self.assertEqual(n9r.marginal(cells['joint_x_p020'])['marginal_rate'], 1.0)

    def test_no_discordance_is_reported_as_no_discordance(self):
        cells = self.cells(None, lambda condition, index: index == 4)
        contrast = n9r.paired(cells['home'], cells['joint_x_p020'])
        self.assertEqual((contrast['gain'], contrast['loss'], contrast['pairs']), (0, 0, 10))

    def test_an_empty_intersection_is_marked_undefined_not_zero(self):
        cells = self.cells(lambda condition, index: (condition == 'home') == (index % 2 == 0),
                           lambda condition, index: index == 5)
        contrast = n9r.paired(cells['home'], cells['joint_x_p020'])
        self.assertEqual(contrast['pairs'], 0)
        self.assertTrue(contrast['undefined'])
        self.assertIsNone(contrast['risk_difference'])
        self.assertIsNone(n9r.marginal(dict(cells['home'], valid=0))['marginal_rate'])

    def test_a_technical_failure_is_counted_separately_from_a_miss(self):
        cells = self.cells(None, lambda condition, index: False)
        cells['joint_x_p020']['errors'] = [{'key': 'abc', 'error': 'episode failed'}]
        cells['joint_x_p020']['unexpected'] = ['extra']
        row = n9r.marginal(cells['joint_x_p020'])
        self.assertEqual(row['technical_failures'], 2)
        self.assertEqual((row['valid'], row['successes']), (10, 0))

    def test_directional_means_weight_four_estimates_equally(self):
        """x+20 gains 0.3 and y+20 gains 0.1, the negative directions gain nothing: the 20 mm mean is
        (0.3 + 0.1 + 0 + 0)/4 = 0.1, and it is a mean of four estimates, not 4/40."""
        rows = [{'model_id': 'act_d24_3101', 'condition_id': 'joint_x_p020',
                 'risk_difference': 0.3, 'pairs': 10, 'gain': 3, 'loss': 0},
                {'model_id': 'act_d24_3101', 'condition_id': 'joint_y_p020',
                 'risk_difference': 0.1, 'pairs': 10, 'gain': 1, 'loss': 0},
                {'model_id': 'act_d24_3101', 'condition_id': 'joint_x_m020',
                 'risk_difference': 0.0, 'pairs': 10, 'gain': 0, 'loss': 0},
                {'model_id': 'act_d24_3101', 'condition_id': 'joint_y_m020',
                 'risk_difference': 0.0, 'pairs': 10, 'gain': 0, 'loss': 0}]
        means = n9r.directional_means(rows, CONFIG)
        twenty = [row for row in means if row['radius_mm'] == 20][0]
        self.assertAlmostEqual(twenty['mean_risk_difference'], 0.1)
        self.assertEqual(twenty['directions_expected'], 4)
        self.assertEqual(twenty['directions_resolved'], 4)
        self.assertEqual(sorted(item['condition'] for item in twenty['constituents']),
                         ['joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020'])
        ten = [row for row in means if row['radius_mm'] == 10][0]
        self.assertIsNone(ten['mean_risk_difference'],
                          'a radius with no constituent rows must not report a mean')
        self.assertEqual(ten['directions_resolved'], 0)

    def test_a_positive_directional_effect_stays_visible(self):
        rows = [{'model_id': 'm', 'condition_id': name, 'risk_difference': value, 'pairs': 10,
                 'gain': int(value * 10), 'loss': 0}
                for name, value in (('joint_x_p020', 0.4), ('joint_x_m020', -0.2),
                                    ('joint_y_p020', 0.0), ('joint_y_m020', 0.0))]
        twenty = [row for row in n9r.directional_means(rows, CONFIG) if row['radius_mm'] == 20][0]
        self.assertAlmostEqual(twenty['mean_risk_difference'], 0.05)
        self.assertAlmostEqual(max(item['risk_difference'] for item in twenty['constituents']), 0.4,
                               'the mean must not hide the direction that improved')

    def block(self, pairs, gain, loss=0):
        return {'pairs': pairs, 'gain': gain, 'loss': loss}

    def joint_cells(self):
        seeds = list(range(91000, 91040))
        cells = {}
        for name, shifted in (('home', False), ('joint_x_p020', True)):
            episodes = {seed: {'success': shifted and (seed % 4 == 1), 'valid': True, 'steps': 10,
                               'timeout': not shifted, 'final_dxy': 0.01, 'final_yaw_error_deg': 1.0,
                               'key': digest(seed)} for seed in seeds}
            cells[name] = {'cell': name, 'model_id': 'm', 'condition_id': name,
                           'kind': 'home' if name == 'home' else 'joint', 'gate': 'PASS',
                           'attempted': 40, 'valid': 40,
                           'successes': sum(1 for row in episodes.values() if row['success']),
                           'excluded': [], 'errors': [], 'unexpected': [], 'episodes': episodes,
                           'elapsed_s': 1.0, 'jobs_hash': 'x', 'checkpoint': 'runs/x'}
        return cells

    def test_block_bootstrap_keeps_its_unit_and_reproduces_its_draws(self):
        tables = n9r.block_tables(self.joint_cells(), CONFIG)
        self.assertEqual(len(tables['joint_x_p020']['blocks']), 4)
        self.assertEqual([block['pairs'] for block in tables['joint_x_p020']['blocks']], [10] * 4)
        self.assertEqual(sum(block['gain'] for block in tables['joint_x_p020']['blocks']), 10)
        payload = n9r.bootstrap_directional(tables, replicates=200, seed=n9r.ANALYSIS_SEED)
        self.assertEqual(payload['replicates'], 200)
        self.assertEqual(payload['analysis_seed'], n9r.ANALYSIS_SEED)
        self.assertEqual(payload['block_size'], 10)
        self.assertEqual(payload['blocks'], 4)
        self.assertEqual(payload['conditions_held_together'], ['joint_x_p020'])
        self.assertEqual(payload['draws_undefined_empty_denominator'], 0)
        self.assertAlmostEqual(payload['point_estimate_risk_difference'], 0.25)
        self.assertLess(payload['percentile_2_5'], payload['percentile_97_5'])
        again = n9r.bootstrap_directional(tables, replicates=200, seed=n9r.ANALYSIS_SEED)
        self.assertEqual(payload['percentile_2_5'], again['percentile_2_5'],
                         'the recorded analysis seed must reproduce the draw')
        empty = n9r.bootstrap_directional({'joint_x_p020': {'blocks': [self.block(0, 0)] * 4}},
                                          replicates=10000)
        self.assertIsNone(empty['percentile_2_5'])
        self.assertEqual(empty['draws_undefined_empty_denominator'], 10000)

    def test_target_only_conditions_are_not_bootstrapped_as_joint(self):
        cells = self.joint_cells()
        cells['target_x_p020'] = dict(cells['joint_x_p020'], condition_id='target_x_p020',
                                      kind='target')
        tables = n9r.block_tables(cells, CONFIG)
        self.assertEqual(sorted(tables), ['joint_x_p020'])

    def build_run(self, run: Path, skip=()):
        from test_n9_spatial_resume import committed_episode
        cells = fixture_cells(self.config, None, lambda condition, index: index % 4 == 0)
        for cell in n9.matrix(self.config):
            if cell['id'] in skip:
                continue
            directory = run / cell['id']
            directory.mkdir(parents=True)
            model = n9.model_of(self.config, cell['model_id'])
            identity = n9.cell_identity(self.config, cell, model,
                n9.condition_of(self.config, cell['condition_id']),
                {'processors': PROCESSORS, 'code': {}, 'seed_base': self.base, 'count': 10})
            jobs = n9.cell_jobs(identity, model['mode'])
            write_json(directory / 'manifest.json', identity)
            write_json(directory / 'jobs.json', jobs)
            write_json(directory / 'batches.json', n9.batch_plan(jobs, model['batch']))
            for index, job in enumerate(jobs):
                committed_episode(directory, job, success=index % 4 == 0)
            write_json(directory / 'gate.json',
                       {'verdict': 'PASS', 'expected': 10, 'observed': 10, 'valid': 10,
                        'successes': 3, 'errors': [], 'unexpected': [],
                        'excluded_reset_seeds': [], 'checkpoint': model['checkpoint'],
                        'jobs_hash': digest(jobs)})
        return cells

    def test_final_mode_refuses_a_partial_matrix_and_partial_mode_names_the_gaps(self):
        missing = ['eval9_act_d24_3102_joint_x_m020']
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            run = Path(tmp) / 'runs' / 'n9_report_fixture'
            run.mkdir(parents=True)
            self.build_run(run, skip=missing)
            payload = n9r.report(run, self.config, final=False)
            self.assertEqual(payload['cells_missing_or_failed'], missing)
            self.assertEqual(payload['cells_pass'], 77)
            self.assertEqual(payload['cells_expected'], 78)
            self.assertEqual(payload['episodes_attempted'], 77 * 10)
            self.assertEqual(payload['episodes_expected'], 7800)
            self.assertTrue(payload['no_confirmatory_p_value_family'])
            self.assertTrue(payload['no_success_threshold_registered'])
            self.assertIn('finite-grid', payload['claim_scope'])
            with self.assertRaises(ValueError) as caught:
                n9r.report(run, self.config, final=True)
            self.assertIn('refuses an incomplete matrix', str(caught.exception))
            payload['config_conditions'] = self.config['conditions']
            paths = n9r.write_outputs(run / 'report', payload)
            for name in ('CELL_COMPLETENESS.csv', 'RESPONSE_CURVES.csv', 'PAIRED_CONTRASTS.csv'):
                self.assertTrue((run / 'report' / name).is_file(), name)
            with open(run / 'report' / 'PAIRED_CONTRASTS.csv', encoding='utf-8') as handle:
                rows = list(__import__('csv').DictReader(handle))
            self.assertEqual(len(rows), 72)
            # Six models by twelve shifted conditions. A cell with no gate still yields its row, with
            # pairs 0 and undefined set, rather than vanishing from the table: an unaccounted cell has
            # to stay visible in the artifact a reviewer reads.
            lost = [row for row in rows if row['condition_id'] == 'joint_x_m020'
                    and row['model_id'] == 'act_d24_3102']
            self.assertEqual(len(lost), 1)
            self.assertEqual(lost[0]['pairs'], '0')
            self.assertEqual(lost[0]['undefined'], 'True')
            self.assertTrue(all(row['pairs'] or row['undefined'] == 'True' for row in rows))
            self.assertEqual(len(paths), 3)

    def test_a_run_with_no_evidence_at_all_is_reported_as_such(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            run = Path(tmp) / 'runs' / 'n9_empty'
            run.mkdir(parents=True)
            payload = n9r.report(run, self.config, final=False)
            self.assertEqual(payload['cells_pass'], 0)
            self.assertEqual(len(payload['cells_missing_or_failed']), 78)
            self.assertEqual(payload['episodes_attempted'], 0)
            self.assertEqual(payload['marginals'][0]['gate'], 'NO_GATE')


if __name__ == '__main__':
    unittest.main()
