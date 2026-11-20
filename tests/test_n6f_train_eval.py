"""Tests for the N6F training-budget control (scripts/n6f_train_eval.py).

N6F is the one stage that can quietly invalidate itself, so these check the parts that make the
comparison meaningful rather than the arithmetic: the training recipe must come from the frozen N6
manifest, the evaluation cells must be paired with the N6D window on purpose, a budget that cannot
hold its own nodes must be refused before the GPU is touched, and an interrupted run must be able
to tell a finished training node from a half-trained one.
"""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import n6f_train_eval as n6f
import n6c_batched_eval as n6c_batched
import n6c_monitor as mon

PAIRED = ROOT / 'runs/n6d_highpower_b10/manifest.json'


def config(**changes):
    base = json.loads((ROOT / 'configs/n6f_d4000.json').read_text(encoding='utf-8'))
    return {**base, **changes}


class ValidateTests(unittest.TestCase):
    def test_registered_config_validates(self):
        c = n6f.validate(config())
        self.assertEqual(c['updates'], 4000)
        self.assertEqual(c['paired_with'], 'runs/n6d_highpower_b10')

    @unittest.skipUnless(PAIRED.exists(), 'N6D has not been launched yet')
    def test_the_paired_window_must_be_declared_as_a_pair(self):
        # Reusing the window without naming the run it pairs with is the silent double-count the
        # audit exists to stop.
        c = {**config(), 'seed_audit': [dict(x, run='other') for x in config()['seed_audit']]}
        with self.assertRaises(ValueError):
            n6f.validate(c)

    def test_refusals(self):
        for bad in (config(schema='n6c-batched-eval-v1'), config(updates=1000),
                    config(arms=['d99']), config(seeds=[9999]),
                    config(bundle='somewhere_else/bundle.json'),
                    config(frozen_manifest='runs/other/manifest.json'),
                    config(pairing_reason=''), config(paired_with='runs/n6c_batched_eval_b10'),
                    config(checkpoint_every=0), config(min_free_gib=0),
                    config(train_hours=1, updates=40000),      # 40000 x 0.68s cannot fit 1 h
                    config(node_hours=1),                      # 150 x 36.6s cannot fit 1 h
                    config(total_hours=1)):                    # cannot hold 2 train+eval cells
            with self.subTest(**{k: v for k, v in bad.items() if k in
                                 ('schema', 'updates', 'arms', 'seeds', 'bundle',
                                  'frozen_manifest', 'pairing_reason', 'paired_with',
                                  'checkpoint_every', 'min_free_gib', 'train_hours',
                                  'node_hours', 'total_hours')}):
                with self.assertRaises(ValueError):
                    n6f.validate(bad)

    def test_rehearsal_shrinks_cells_without_losing_the_pins(self):
        c = n6f.validate(config(rehearsal=True, updates=2000, eval_count=4, max_steps=60,
                                train_hours=1, node_hours=1, total_hours=2))
        self.assertTrue(c['rehearsal'])
        with self.assertRaises(ValueError):
            n6f.validate(config(rehearsal=True, bundle='elsewhere.json'))

    def test_only_a_rehearsal_may_shorten_a_cell(self):
        """max_steps sits in the rollout identity, so a formal 60-step cell would be compared
        against 1000-step cells. It survived one refactor that moved it out of the exemption."""
        short = dict(rehearsal=True, updates=2000, eval_count=4, max_steps=60, train_hours=1,
                     node_hours=1, total_hours=2)
        n6f.validate(config(**short))
        n6f.validate(config(**{**short, 'max_steps': 1000}))
        with self.assertRaises(ValueError) as ctx:
            n6f.validate(config(max_steps=60))
        self.assertIn('1000-step', str(ctx.exception))


class PlanTests(unittest.TestCase):
    def test_train_precedes_its_own_evaluation(self):
        nodes = n6f.plan(config())
        self.assertEqual([n['kind'] for n in nodes], ['train', 'eval', 'train', 'eval'])
        for index, node in enumerate(nodes):
            if node['kind'] == 'eval':
                self.assertEqual(node['depends'], nodes[index - 1]['id'])
                self.assertEqual(node['updates'], 4000)

    def test_node_done_distinguishes_a_complete_training_from_a_partial_one(self):
        # Keys taken from the real receipt written by train_diffusion, not invented: a fixture that
        # invents keys is how the wrong check passed its own test and then failed the live run.
        complete = {'status': 'COMPLETE', 'policy': 'diffusion', 'updates': 4000,
                    'checkpoint': 'x', 'validation_l1': 0.18, 'elapsed': 1997.6,
                    'trained': True, 'learnability_validated': False}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            train = {'id': 'train_b_d24_4201_u4000', 'kind': 'train', 'updates': 4000,
                     'arm': 'd24', 'seed': 4201}
            evaluate = {'id': 'eval_f_d24_4201_u4000', 'kind': 'eval', 'updates': 4000,
                        'arm': 'd24', 'seed': 4201, 'depends': train['id']}
            c = config()
            (run / train['id']).mkdir()
            (run / evaluate['id'] / 'episodes').mkdir(parents=True)
            self.assertFalse(n6f.node_done(run, train, c), 'no receipt at all')
            write(run, train['id'], dict(complete, updates=2000))
            self.assertFalse(n6f.node_done(run, train, c), 'a half-trained node is not done')
            write(run, train['id'], dict(complete, trained=False))
            self.assertFalse(n6f.node_done(run, train, c), 'untrained is not done')
            write(run, train['id'], complete)
            self.assertTrue(n6f.node_done(run, train, c))
            # heartbeat.json carries total_updates instead; accept that spelling as well.
            write(run, train['id'], {'status': 'COMPLETE', 'trained': True, 'total_updates': 4000})
            self.assertTrue(n6f.node_done(run, train, c))
            self.assertFalse(n6f.node_done(run, evaluate, c), 'no gate.json yet')
            self.assertEqual(mon.train_state(run, [train, evaluate], c), (1, 1, 0.),
                             'the monitor must agree with the runner')


def write(run, node_id, receipt):
    (run / node_id / 'terminal.json').write_text(json.dumps(receipt), encoding='utf-8')


class ScheduleKnobTests(unittest.TestCase):
    """N8-A only isolates the schedule if the cosine really normalises over schedule_updates.

    The reference values below are exact cosine values at 60, 90 and 120 degrees, derived from
    geometry rather than recomputed from the function under test: a test that re-derives the expected
    number with the same expression is green no matter what the implementation does. With
    warmup=500 and denominator=2000 the reachable exact points sit at steps 1000, 1250, 1500, 2000.
    """

    STRETCHED = {'lr': 1e-4, 'warmup': 500, 'updates': 1000, 'schedule_updates': 2000}

    def test_the_curve_follows_schedule_updates_not_the_update_count(self):
        import math
        from n6_diffusion import lr_multiplier
        for step, expected in ((1000, .75), (1250, .5), (1500, .25), (2000, 0.)):
            self.assertAlmostEqual(lr_multiplier(self.STRETCHED, step), expected, places=12,
                                   msg=f'step {step} is 0.5*(1+cos({180 * (step - 500) / 1500:.0f} deg))')
        self.assertAlmostEqual(lr_multiplier(self.STRETCHED, 1000),
                               .5 * (1 + math.cos(math.pi / 3)), places=12)

    def test_warmup_is_untouched_by_the_denominator(self):
        from n6_diffusion import lr_multiplier
        self.assertEqual(lr_multiplier(self.STRETCHED, 250), .5)
        self.assertEqual(lr_multiplier(self.STRETCHED, 500), 1.)

    def test_the_coupled_default_reproduces_every_earlier_stage(self):
        """schedule_updates=None must leave the historical curve alone, or the N6 line breaks."""
        from n6_diffusion import lr_multiplier, schedule_denominator
        coupled = {'warmup': 500, 'updates': 1000, 'schedule_updates': None}
        self.assertEqual(schedule_denominator(coupled), 1000)
        self.assertEqual(schedule_denominator({**coupled, 'schedule_updates': 4000}), 4000)
        # The number N6F actually recorded at its last step: a coupled 1000-update run is at zero LR
        # there, while the stretched one is still at ~0.95. That gap is the confound N8-A removes.
        self.assertAlmostEqual(lr_multiplier(coupled, 999), 0., places=4)
        self.assertGreater(lr_multiplier({**coupled, 'schedule_updates': 4000}, 999), 0.94)

    def test_the_spec_refuses_a_schedule_that_cannot_be_met(self):
        from n6_diffusion import diffusion_spec, validate_diffusion_spec
        validate_diffusion_spec({**diffusion_spec(), 'schedule_updates': 4000})
        for bad in (0, -1, 1e4, '4000', 500, 40001):
            with self.subTest(schedule_updates=bad):
                with self.assertRaises(ValueError):
                    validate_diffusion_spec({**diffusion_spec(), 'schedule_updates': bad})


class N8SchemaTests(unittest.TestCase):
    """Each N8 schema is allowed to vary exactly one thing, and that is what these assert.

    N8-A differs from an N6D checkpoint by the cosine denominator alone; N8-B differs by the
    optimizer seed alone. A config that also changes the other axis answers a different question than
    its own `question` field claims, so validation has to refuse it rather than run it.
    """

    def setUp(self):
        self.schedule = json.loads((ROOT / 'configs/n8a_schedule_isolated.json')
                                   .read_text(encoding='utf-8'))
        self.replicate = json.loads((ROOT / 'configs/n8b_replicate_1000u.json')
                                    .read_text(encoding='utf-8'))

    def test_both_registered_configs_validate_and_plan(self):
        for c in (self.schedule, self.replicate):
            with self.subTest(identity=c['identity']):
                done = n6f.validate(c)
                nodes = n6f.plan(done)
                self.assertEqual([n['kind'] for n in nodes], ['train', 'eval'] * len(done['seeds']))
                # The schedule is recorded on the node so a resumed cell cannot silently re-train
                # under a denominator the checkpoint was not made with.
                self.assertEqual({n['schedule_updates'] for n in nodes},
                                 {done.get('schedule_updates') or done['updates']})
                self.assertTrue(all(n['id'].startswith(('train_b_', 'eval_h_', 'eval_i_'))
                                    for n in nodes))

    def test_cell_names_distinguish_the_schemas(self):
        self.assertEqual([n['id'] for n in n6f.plan(self.schedule)][:2],
                         ['train_b_d24_4201_u1000s4000', 'eval_h_d24_4201_u1000s4000'])
        self.assertEqual([n['id'] for n in n6f.plan(self.replicate)][:2],
                         ['train_b_d24_4301_r1000', 'eval_i_d24_4301_r1000'])
        # The finished N6F names must not move: they are inside a committed run identity.
        self.assertEqual([n['id'] for n in n6f.plan(config())][:2],
                         ['train_b_d24_4201_u4000', 'eval_f_d24_4201_u4000'])

    def test_the_schedule_stage_refuses_to_change_anything_but_the_denominator(self):
        # Each case names the phrase the refusal must carry, so a config that dies for an unrelated
        # reason cannot pass as "correctly refused".
        refusals = [({'updates': 4000}, 'update count'),
                   ({'schedule_updates': 1000}, 'nothing is isolated'),
                   ({'schedule_updates': None}, 'nothing is isolated'),
                   ({'seeds': [4301]}, 'reuse the baseline seeds'),
                   ({'seeds': [4201, 4399]}, 'reuse the baseline seeds')]
        for bad, phrase in refusals:
            with self.subTest(**{k: str(v) for k, v in bad.items()}):
                with self.assertRaises(ValueError) as ctx:
                    n6f.validate({**self.schedule, **bad})
                self.assertIn(phrase, str(ctx.exception))

    def test_the_replication_stage_refuses_reused_seeds_and_a_bent_schedule(self):
        for bad in ({'seeds': [4201, 4301]}, {'schedule_updates': 4000},
                    {'updates': 2000}, {'paired_with': 'runs/n6f_d4000_b10'}):
            with self.subTest(**{k: str(v) for k, v in bad.items()}):
                with self.assertRaises(ValueError):
                    n6f.validate({**self.replicate, **bad})

    def test_the_4000_update_replication_must_pair_with_the_run_that_committed_it(self):
        four = json.loads((ROOT / 'configs/n8b_replicate_4000u.json').read_text(encoding='utf-8'))
        self.assertEqual(n6f.validate(four)['paired_with'], 'runs/n6f_d4000_b10')
        with self.assertRaises(ValueError):
            n6f.validate({**four, 'paired_with': 'runs/n6d_highpower_b10'})

    def test_the_schedule_config_is_registered_where_a_launch_would_find_it(self):
        """A config nobody registered is a config that cannot be launched, and a preflight run by
        hand proves nothing about the chain or the wrapper."""
        import importlib
        import n6_chain
        registered = {key: stage for key, stage in n6_chain.STAGES.items() if key.startswith('n8')}
        self.assertEqual(set(registered), {'n8a', 'n8b1000', 'n8b4000'})
        for key, stage in registered.items():
            with self.subTest(stage=key):
                c = json.loads((ROOT / stage['config']).read_text(encoding='utf-8'))
                runner = importlib.import_module(stage['script'][:-3])
                self.assertIs(stage['validator'], runner.validate)
                n6f.validate(c)
                n6c_batched.formal_run_path(ROOT / stage['run'], n6f.FORMAL_PREFIXES)

    def test_each_schema_names_its_eval_cells_so_the_ledger_can_tell_them_apart(self):
        """PF-1 and PF-2 resolve a cell by its node id, so two schemas sharing a prefix would merge
        an N8 replication cell into the N6F cell it is meant to be independent of."""
        prefixes = {schema: n6f.EVAL_PREFIX[schema] for schema in
                    (n6f.SCHEMA, n6f.SCHEDULE_SCHEMA, n6f.REPLICATE_SCHEMA)}
        self.assertEqual(len(set(prefixes.values())), len(prefixes), f'{prefixes}')
        used = {}
        for c in (config(), self.schedule, self.replicate):
            ids = [n['id'] for n in n6f.plan(c) if n['kind'] == 'eval']
            used[c['schema']] = '_'.join(ids[0].split('_')[:2])
        self.assertEqual(used[n6f.SCHEMA], 'eval_f')
        self.assertEqual(used[n6f.SCHEDULE_SCHEMA], 'eval_h')
        self.assertEqual(used[n6f.REPLICATE_SCHEMA], 'eval_i')


class MonitorRenderingTests(unittest.TestCase):
    def test_train_rows_render_instead_of_episode_bars(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'n6f_d4000_b10'
            (run / 'train_b_d24_4201_u4000').mkdir(parents=True)
            (run / 'eval_f_d24_4201_u4000').mkdir()
            (run / 'manifest.json').write_text(json.dumps({
                'config': {'eval_count': 150, 'batch': 10, 'total_hours': 8, 'max_steps': 1000,
                           'seconds_per_update': 0.68, 'seconds_per_episode': 36.6},
                'plan': [{'id': 'train_b_d24_4201_u4000', 'kind': 'train', 'updates': 4000},
                         {'id': 'eval_f_d24_4201_u4000', 'kind': 'eval', 'updates': 4000}]},
                ensure_ascii=False), encoding='utf-8')
            (run / 'train_b_d24_4201_u4000' / 'heartbeat.json').write_text(
                json.dumps({'status': 'RUNNING', 'updates': 1500}), encoding='utf-8')
            (run / 'heartbeat.json').write_text(
                json.dumps({'status': 'RUNNING', 'node': 'train_b_d24_4201_u4000'}),
                encoding='utf-8')
            lines = '\n'.join(mon.snapshot(run))
        self.assertIn('TRAIN', lines)
        self.assertIn('1500/4000', lines)
        self.assertIn('trains 0/1', lines)
        self.assertIn('<== running', lines)


if __name__ == '__main__':
    unittest.main()
