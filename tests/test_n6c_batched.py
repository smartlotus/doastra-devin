"""Tests for the batched group-b evaluator and its read-only monitor.

These cover the two defects that stopped the formal run on 2026-09-18, plus the guards that keep
a new experiment identity from quietly re-reading committed episode cells:

  1. the rollout must keep the policy's batch dimension constant when episodes finish early;
  2. a new eval seed base must prove disjointness against the audited committed ranges;
  3. the monitor must degrade to a waiting frame instead of raising when there is no manifest.

No GPU, checkpoint or environment instantiation is required: the rollout is driven through the
seams BatchRollout already provides.
"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import n6c_batched_eval as n6c
import n6c_monitor as mon
import n6b_diffusion_eval as n6e


def job(index, seed_base=85000):
    condition = {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]}
    seed = seed_base + index
    item = {'variant': 'diffusion', 'condition': condition, 'seed': seed, 'repeat': 0,
            'inference_seed': 1000000 + seed, 'checkpoint_hash': '0' * 64}
    item['key'] = n6c.stable_key('student-eval-v1', 'diffusion', 'home', seed, '0' * 64)
    return item


class FakeEnv:
    """One PushT slot: reports success from `die_at` steps onward, never truncates."""

    def __init__(self, die_at):
        self.die_at = die_at
        self.steps = 0

    def step(self, action):
        self.steps += 1
        done = self.steps >= self.die_at
        return {'state': np.zeros(5, dtype=float)}, 0.0, done, False, {}


class StubRollout(n6c.BatchRollout):
    """BatchRollout with the GPU seams replaced; the loop under test is the real one."""

    def __init__(self, die_at_by_slot):
        self.batch_sizes = []
        self.envs = [(FakeEnv(die_at), 1) for die_at in die_at_by_slot]
        self.np = np
        self.torch = types.SimpleNamespace(
            manual_seed=lambda value: None, cuda=types.SimpleNamespace(
                is_available=lambda: False))
        self.bundle = (types.SimpleNamespace(reset=lambda: None,
                                             config=types.SimpleNamespace(action_dim=2)),
                       None, None)

    def open_envs(self, count, max_steps):
        pass

    def close(self):
        pass

    def reset_env(self, slot, condition, seed):
        return {'state': np.zeros(5, dtype=float)}

    def warmup(self, obs):
        return 2

    def truth(self, slot, obs):
        env, _ = self.envs[slot]
        hit = env.steps >= env.die_at
        distance = 0.01 if hit else 0.5
        # check_arrays re-derives dxy and yaw_error from the pose arrays, so they must agree here.
        return {'block_xy': np.array([distance, 0.0]), 'target_xy': np.array([0.0, 0.0]),
                'block_yaw': 0.0, 'target_yaw': 0.0, 'ee_xy': np.array([0.5, 0.5]),
                'joint_state': np.zeros(5), 'dxy': distance,
                'yaw_error_deg': 0.0, 'coverage': 1.0 if hit else 0.0}

    def step_batch(self, obs_list):
        # Recording the width here is what proves the constant-batch rule.
        self.batch_sizes.append(len(obs_list))
        return np.zeros((len(obs_list), 2)), 1.0


class ConstantBatchRolloutTests(unittest.TestCase):
    def test_finished_episodes_do_not_shrink_the_policy_batch(self):
        backend = StubRollout([3, 999, 999])
        results = backend.rollout([job(0), job(1), job(2)], max_steps=6)
        self.assertEqual(set(backend.batch_sizes), {3},
                         f'policy batch width varied: {backend.batch_sizes}')
        # The loop stops when every slot is finished, or at max_steps for the survivors.
        self.assertEqual(len(backend.batch_sizes), 6)

    def test_only_alive_slots_are_stepped_and_recorded(self):
        backend = StubRollout([3, 999])
        results = backend.rollout([job(0), job(1)], max_steps=5)
        (first_job, first, _), (second_job, second, _) = results
        self.assertTrue(first['success'])
        self.assertEqual(first['steps'], 3)
        self.assertEqual(backend.envs[0][0].steps, 3, 'a finished slot must not keep stepping')
        self.assertFalse(second['success'])
        self.assertEqual(second['steps'], 5)
        self.assertTrue(second['timeout'])
        self.assertEqual(first['batch_size'], 2)

    def test_records_still_satisfy_the_shared_array_contract(self):
        from spatial.workflow import check_arrays
        backend = StubRollout([2, 999])
        results = backend.rollout([job(0), job(1)], max_steps=4)
        for _, row, arrays in results:
            check_arrays(arrays, row)   # raises ValueError if the batched record is malformed


class ValidateTests(unittest.TestCase):
    def base(self):
        return n6c.validate(n6c.read_json(ROOT / 'configs/n6c.json'))

    def test_registered_config_still_plans_both_roles(self):
        plan = n6c.plan(self.base())
        self.assertEqual(len(plan), 8)
        self.assertEqual([node['role'] for node in plan][:2], ['final', 'initial'])

    def test_high_power_config_is_accepted(self):
        c = n6c.validate(n6c.read_json(ROOT / 'configs/n6d_highpower.json'))
        plan = n6c.plan(c)
        self.assertEqual([node['role'] for node in plan], ['final'] * 4)
        self.assertEqual(c['eval_seed_base'] + c['eval_count'] - 1, 86149)

    def test_registered_cells_cannot_be_reshaped(self):
        def mutate(**changes):
            def apply(config):
                config.update(changes)
                return config
            return apply

        for change in (mutate(eval_count=25), mutate(roles=['final']),
                       mutate(max_steps=500), mutate(arms=['d8'])):
            broken = change(copy.deepcopy(self.base()))
            with self.assertRaises(ValueError):
                n6c.validate(broken)

    def test_a_new_seed_base_must_prove_disjointness(self):
        high = n6c.read_json(ROOT / 'configs/n6d_highpower.json')
        with self.assertRaises(ValueError):
            n6c.validate({**high, 'seed_audit': []})
        overlapping = {**high, 'seed_audit': [{'from': 86100, 'to': 86200}], 'eval_count': 150}
        with self.assertRaises(ValueError):
            n6c.validate(overlapping)

    def test_paired_window_must_start_at_and_fit_inside_the_audited_range(self):
        audit = [{'from': 86000, 'to': 86149, 'run': 'runs/n6d_highpower_b10'}]
        declaring = {'eval_seed_base': 86000, 'pairing_reason': 'paired cells', 'seed_audit': audit,
                     'paired_with': 'runs/n6d_highpower_b10'}
        n6c.assert_seed_window_free({**declaring, 'eval_count': 150})     # exact cell
        n6c.assert_seed_window_free({**declaring, 'eval_count': 4})       # rehearsal subset
        with self.assertRaises(ValueError):
            n6c.assert_seed_window_free({**declaring, 'eval_count': 200})  # wider than committed
        with self.assertRaises(ValueError):
            n6c.assert_seed_window_free({**declaring, 'eval_seed_base': 86050, 'eval_count': 150})
        with self.assertRaises(ValueError):
            n6c.assert_seed_window_free({**declaring, 'eval_count': 150, 'paired_with': 'other'})
        with self.assertRaises(ValueError):
            n6c.assert_seed_window_free({**declaring, 'eval_count': 150, 'pairing_reason': ''})

    def test_a_disclosed_overlap_is_allowed_and_a_fresh_window_is_clean(self):
        """Two cases the original guard conflated, which nearly cost N8-A its launch.

        A stage that re-reads a window it names is doing the paired thing even when it pairs with a
        different run than the one that committed the overlap -- N8-A pairs with N6D while N6F and N7
        also sit on 86000-86149. Refusing that pushed configs to delete disclosures, which hides the
        very sharing the audit exists to record. A disjoint window is clean on its own merits and must
        not fall into the "overlaps committed windows" branch.
        """
        audit = [{'from': 86000, 'to': 86149, 'run': 'runs/n6d_highpower_b10'},
                 {'from': 86000, 'to': 86149, 'run': 'runs/n6f_d4000_b10'},
                 {'from': 86000, 'to': 86149, 'run': 'runs/n7_act_paired'}]
        shared = {'eval_seed_base': 86000, 'eval_count': 150, 'seed_audit': audit,
                  'paired_with': 'runs/n6d_highpower_b10', 'pairing_reason': 'paired cells'}
        n6c.assert_seed_window_free(shared)
        # Same overlap, but declared as a pair against a different owner of the window.
        n6c.assert_seed_window_free({**shared, 'paired_with': 'runs/n6f_d4000_b10'})
        # A window nobody has used: the audit lists other ranges, none of them this one.
        n6c.assert_seed_window_free({'eval_seed_base': 90000, 'eval_count': 150,
                                     'seed_audit': audit})
        # The same fresh window with no audit at all is still refused: silence is the failure mode.
        with self.assertRaises(ValueError):
            n6c.assert_seed_window_free({'eval_seed_base': 90000, 'eval_count': 150})

    def test_high_power_cells_must_actually_be_larger(self):
        high = n6c.read_json(ROOT / 'configs/n6d_highpower.json')
        with self.assertRaises(ValueError):
            n6c.validate({**high, 'eval_count': 10})


class N6EConfigTests(unittest.TestCase):
    def config(self):
        return n6e.read_json(ROOT / 'configs/n6e_highpower.json')

    def test_plans_final_nodes_over_the_n5_layout(self):
        plan = n6e.plan(n6e.validate(self.config()))
        self.assertEqual(len(plan), 4)
        self.assertEqual({node['role'] for node in plan}, {'final'})
        self.assertTrue(all(node['id'].startswith('eval_e_') for node in plan))
        for node in plan:
            self.assertTrue((ROOT / node['checkpoint'] / 'model.safetensors').is_file(), node)

    def test_seed_window_is_disjoint_from_every_audited_cell(self):
        c = n6e.validate(self.config())
        window = set(range(c['eval_seed_base'], c['eval_seed_base'] + c['eval_count']))
        for used in c['seed_audit']:
            self.assertFalse(window & set(range(used['from'], used['to'] + 1)), used['cell'])

    def test_refusals(self):
        def mutate(**changes):
            def apply(config):
                config.update(changes)
                return config
            return apply

        def drop(key):
            def apply(config):
                config.pop(key)
                return config
            return apply

        for change in (drop('seed_audit'), mutate(seed_audit=[{'from': 87000, 'to': 87999}]),
                       mutate(eval_count=20), mutate(policy='diffusion'),
                       mutate(mode='diffusion'), mutate(seeds=[4201, 4202])):
            broken = change(self.config())
            with self.assertRaises(ValueError):
                n6e.validate(broken)

    def test_mode_must_be_a_registered_variant(self):
        # Regression: the first N6E node died on the GPU with KeyError 'act' because `act` is not a
        # registered variant name; evaluate_student resolves the backend through variants()[mode].
        c = self.config()
        self.assertEqual(c['mode'], 'act_a0')
        with self.assertRaises(ValueError):
            n6e.validate({**c, 'mode': 'act'})
        with self.assertRaises(ValueError):
            n6e.validate({**c, 'mode': 'diffusion'})
        with self.assertRaises(ValueError):
            n6e.validate({**c, 'policy': 'diffusion'})

    def test_n6b_cells_stay_pinned(self):
        b = n6e.read_json(ROOT / 'configs/n6b.json')
        self.assertEqual(len(n6e.plan(n6e.validate(b))), 8)
        with self.assertRaises(ValueError):
            n6e.validate({**b, 'eval_count': 40})


class StartVerificationTests(unittest.TestCase):
    """A detached start that is believed on sight is how a dead stage looks alive."""

    def test_a_heartbeat_this_start_did_not_write_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'heartbeat.json'
            self.assertIsNone(n6c.fresh_heartbeat(path, 0.0))
            path.write_text('{"status": "FAILED"}', encoding='utf-8')
            stale = path.stat().st_mtime
            self.assertIsNone(n6c.fresh_heartbeat(path, stale), 'the old failure must not count')
            time.sleep(0.01)
            path.write_text('{"status": "RUNNING", "node": "eval_g_d8_3101_final"}',
                            encoding='utf-8')
            fresh = n6c.fresh_heartbeat(path, stale)
            self.assertEqual(fresh['status'], 'RUNNING')
            path.write_text('not json', encoding='utf-8')
            self.assertIsNone(n6c.fresh_heartbeat(path, 0.0))

    def test_a_fresh_heartbeat_still_saying_failed_is_not_a_live_start(self):
        for status in ('FAILED', 'PAUSED', 'TOTAL_BUDGET', 'NODE_BUDGET', None, 'RUNNING'):
            alive, read = n6c.heartbeat_alive({'status': status})
            self.assertEqual(alive, status == 'RUNNING', status)
            self.assertEqual(read, status)
        self.assertEqual(n6c.heartbeat_alive(None), (False, None))
    def test_start_detached_cannot_inherit_a_default_prefix_list(self):
        """The shared detached launcher used to re-check the run name against its own module's
        names, so a stage that was legal for its own runner died after leaving the bat file. It now
        demands the caller's list, and every caller must supply one."""
        import inspect
        import n6f_train_eval
        with self.assertRaises(ValueError) as ctx:
            n6c.start_detached('runs/n7_act_paired', {}, 'configs/n7_act_paired.json')
        self.assertIn('FORMAL_PREFIXES', str(ctx.exception))
        sources = {'n6b_diffusion_eval': __import__('n6b_diffusion_eval'),
                   'n6f_train_eval': n6f_train_eval, 'n6c_batched_eval': n6c}
        for name, module in sources.items():
            body = inspect.getsource(module)
            calls = [index for index in range(len(body))
                     if body.startswith('start_detached(', index)
                     and not body[:index].rstrip().endswith('def')]
            self.assertTrue(calls, f'{name} no longer calls start_detached?')
            for index in calls:
                window = body[index:index + 220]
                self.assertIn('prefixes=FORMAL_PREFIXES', window,
                              f'{name} must pass its own FORMAL_PREFIXES to the shared launcher: '
                              f'{window.splitlines()[0].strip()}')
        for name in ('n6c_a', 'n6d_a', 'n6e_a', 'n6b_a'):
            n6c.formal_run_path(ROOT / 'runs' / name, ('n6b', 'n6c', 'n6d', 'n6e'))
        for name in ('n9_a', 'campaign_x'):
            with self.assertRaises(ValueError):
                n6c.formal_run_path(ROOT / 'runs' / name, ('n6b', 'n6c', 'n6d', 'n6e'))
        with self.assertRaises(ValueError):
            n6c.formal_run_path(ROOT / '.runtime' / 'n6d_a', ('n6b', 'n6c', 'n6d', 'n6e'))

    def test_every_registered_stage_is_acceptable_to_the_runner_that_launches_it(self):
        """The default list is not what bites: each runner passes its own prefixes, and a new stage
        that passes validation, gets a wrapper and a chain entry can still die at launch because its
        runner was never told about it. Walk the registry instead of a hand-written list."""
        import importlib
        import n6_chain
        for key, stage in n6_chain.STAGES.items():
            runner = importlib.import_module(stage['script'][:-3])
            self.assertTrue(hasattr(runner, 'FORMAL_PREFIXES'),
                            f'{key}: {stage["script"]} has no declared FORMAL_PREFIXES')
            name = Path(stage['run']).name
            self.assertTrue(name.startswith(runner.FORMAL_PREFIXES),
                            f'{key}: {stage["script"]} would refuse to write into {stage["run"]}'
                            f' -- formal_run_path matches on prefix')
            n6c.formal_run_path(ROOT / stage['run'], runner.FORMAL_PREFIXES)
        with self.assertRaises(ValueError):
            n6c.formal_run_path(ROOT / 'runs/n8_something', n6c.FORMAL_PREFIXES)
        with self.assertRaises(ValueError):
            n6c.formal_run_path(ROOT / '.runtime/n7_act_paired',
                                importlib.import_module('n6b_diffusion_eval').FORMAL_PREFIXES)


class StageLabelTests(unittest.TestCase):
    """The stage header described one experiment and mislabelled every other one."""

    def test_batched_diffusion_and_serial_act_describe_themselves(self):
        diffusion = {'policy': 'diffusion', 'mode': 'diffusion', 'condition': 'home', 'batch': 10,
                     'eval_count': 150, 'roles': ['final']}
        act = {'policy': 'act', 'mode': 'act_a0', 'condition': 'home', 'workers': 1,
               'eval_count': 150, 'roles': ['final']}
        train_eval = {'policy': 'diffusion', 'mode': 'diffusion', 'condition': 'home', 'batch': 10,
                      'eval_count': 150, 'updates': 4000}
        diffusion_line = mon.stage_description(diffusion)
        act_line = mon.stage_description(act)
        self.assertIn('batched B=10', diffusion_line)
        self.assertNotIn('batch=?', diffusion_line)
        self.assertIn('serial', act_line)
        self.assertIn('act/act_a0', act_line)
        self.assertNotIn('diffusion', act_line, 'the ACT stage must not inherit the diffusion label')
        self.assertIn('4000 updates', mon.stage_description(train_eval))
        self.assertIn('150 episodes/cell', act_line)

    def test_an_empty_config_degrades_instead_of_raising(self):
        line = mon.stage_description({})
        self.assertIn('?', line)

    def test_the_campaign_monitor_points_at_the_stage_monitor_it_cannot_render(self):
        import live_monitor as live
        self.assertTrue(live.stage_managed_elsewhere(Path('runs/n7_act_paired')))
        self.assertTrue(live.stage_managed_elsewhere(Path('runs/n6d_highpower_b10')))
        self.assertFalse(live.stage_managed_elsewhere(Path('runs/student_campaign_n2')))
        self.assertFalse(live.stage_managed_elsewhere(None))
        # the pointer must name a wrapper that exists on disk
        name = Path('runs/n7_act_paired').name.split('_')[0].upper()
        self.assertTrue((ROOT / f'监控{name}.bat').is_file(), f'监控{name}.bat is missing')


class MonitorTests(unittest.TestCase):
    def test_missing_manifest_degrades_instead_of_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            lines = mon.snapshot(Path(tmp) / 'n6d_highpower_b10')
        self.assertIn('waiting for', lines[0])

    def test_in_flight_node_without_progress_is_still_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ('eval_a_final', 'eval_b_final'):
                (run / name).mkdir()
            (run / 'eval_a_final' / 'gate.json').write_text(json.dumps({'verdict': 'PASS'}))
            (run / 'eval_a_final' / 'elapsed.json').write_text(json.dumps({'seconds': 600.0}))
            left, per_node, measured = mon.eta_of(run, ['eval_a_final', 'eval_b_final'])
        self.assertEqual(per_node, 600.0)
        self.assertTrue(measured)
        self.assertEqual(left, 600.0, 'the in-flight node counts as one full node')

    def test_no_rate_information_is_reported_as_unknown_not_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'eval_a_final').mkdir()
            left, per_node, measured = mon.eta_of(run, ['eval_a_final'])
        self.assertIsNone(left)
        self.assertFalse(measured)

    def test_live_tick_rate_projects_the_remaining_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'eval_a_final').mkdir()
            (run / 'eval_a_final' / 'progress.json').write_text(json.dumps(
                {'tick': 250, 'tick_limit': 1000, 'batch_number': 1, 'batches': 2,
                 'batch_elapsed_s': 100.0}))
            left, per_node, measured = mon.eta_of(run, ['eval_a_final'])
        self.assertFalse(measured)
        self.assertAlmostEqual(per_node, 800.0)      # 2 batches x 1000 ticks x 0.4 s
        self.assertAlmostEqual(left, 1750 * 0.4, places=3)   # batch 1 remainder plus batch 2


if __name__ == '__main__':
    unittest.main()
