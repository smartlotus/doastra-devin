"""Tests for the 5000 revision.

No real weights, GPU, provider or training run: stub tensors/dicts exercise the
schedule, v2 state round-trip, resume refusal and reporting.  The engine byte hash
test is the regression guard for the frozen kernel.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.pi0_modelscope_formal_20261031_5000 import (CONTRACT_5000_SHA, DATA_BINDING_SHA,
                                                          ENGINE_SHA, SOURCE_MANIFEST_CANONICAL_SHA,
                                                          SOURCE_MANIFEST_SHA)
from research.pi0_modelscope_formal_20261031_5000 import gate
from research.pi0_modelscope_formal_20261031_5000.engine_integrity import check_engine
from research.pi0_modelscope_formal_20261031_5000.engine_v2 import run as train
from research.pi0_modelscope_formal_20261031_5000.gate import (assert_not_downgraded, load_gate,
                                                               parse_schedule, resolve_profile,
                                                               sha_path)
from research.pi0_modelscope_formal_20261031_5000.reporting import write_all, write_validation_curve
from research.pi0_modelscope_formal_20261031_5000.schedule import (CosineScheduler,
                                                                   evaluation_caps)
from research.pi0_modelscope_formal_20261031_5000.state_v2 import (CheckpointsV2, ErrorCounter,
                                                                   JsonSerializer, REAL, TIER_REAL)

GATE_DIR = ROOT / 'reports/pi0_modelscope_amd_20261028/contract_5000_20261031'
CONTRACT = GATE_DIR / 'CONTRACT_5000.json'
DATA_BINDING = GATE_DIR / 'DATA_BINDING.json'
SOURCE_MANIFEST = GATE_DIR / 'SOURCE_MANIFEST.json'
CONTRACT_250 = ROOT / 'plans/pi0_min_train_20261021/SCIENCE_NEXT_004.json'


class MemoryProvider:
    execution_kind = REAL

    def __init__(self):
        self.objects = {}

    def commit(self, path, role):
        data = Path(path).read_bytes()
        digest_value = hashlib.sha256(data).hexdigest()
        self.objects[digest_value] = data
        return dict(tier=TIER_REAL, sha256=digest_value, bytes=len(data),
                    provider='memory', observed_epoch=time.time(), role=role)


class FakeBackend:
    execution_kind = REAL

    def __init__(self):
        self.step = 0
        self.optimizer = dict(state={}, param_groups=[])
        self.lrs = []

    def update(self, raw, lr, event):
        event('forward_entered')
        event('forward_returned')
        self.step += 1
        self.lrs.append(lr)
        return dict(loss=1.0 / self.step, grad_norm=0.5,
                    input_hash={'stub': str(self.step)}, valid_action_vectors=3)

    def snapshot(self):
        return dict(parameters={'w': [1.0, float(self.step)]}, parameter_order=['w'],
                    optimizer=copy.deepcopy(self.optimizer),
                    rng=dict(python=[], numpy=[], torch=[], cuda=[]),
                    frozen_hashes={'frozen': '0' * 64},
                    precision='native_bfloat16_with_selected_float32', scaler=None)

    def restore(self, saved):
        self.step = int(saved['parameters']['w'][1])
        self.optimizer = copy.deepcopy(saved['optimizer'])


class FailingBackend(FakeBackend):
    def update(self, raw, lr, event):
        if self.step == 1:
            raise ValueError('stub nonfinite update')
        return super().update(raw, lr, event)


class FakeData:
    def __init__(self, identity, start=0):
        self.identity, self.n = identity, start

    def next_raw(self):
        self.n += 1
        return {}, dict(episode_id='ep' + str(self.n), root=1, condition='home', anchor=0)

    def state(self):
        return dict(manifest_sha256=self.identity['data_manifest_sha256'],
                    sampler=dict(rngs=[{}, {}, {}], exposure=[self.n],
                                 condition_exposure=[self.n, 0]))

    def restore(self, saved):
        self.n = sum(int(value) for value in saved['sampler']['exposure'])


def fake_identity(updates=6, **override):
    identity = dict(schema='pi0.common96.identity.v2', updates=updates,
                    scientific_contract_sha256='a' * 64, data_binding_sha256='b' * 64,
                    source_manifest_sha256='c' * 64, data_manifest_sha256='d' * 64,
                    stats_sha256='e' * 64, base_sha256='f' * 64, recipe_sha256='1' * 64,
                    tokenizer_sha256='2' * 64, config_sha256='3' * 64)
    identity.update(override)
    return identity


def fake_source(identity):
    return dict(path='SOURCE_MANIFEST.json', sha256=identity['source_manifest_sha256'],
                canonical_sha256='4' * 64, bytes=100, git_commit='UNAVAILABLE',
                git_dirty='UNAVAILABLE')


def build_checkpoints(tmp, identity, updates=6):
    scheduler = CosineScheduler(total_updates=updates, warmup_updates=2,
                                lr_max=2.5e-5, lr_min=2.5e-6)
    provider = MemoryProvider()
    checkpoints = CheckpointsV2(Path(tmp) / 'checkpoints', identity, REAL, provider,
                                scheduler, serializer=JsonSerializer())
    return checkpoints, provider, scheduler


class GateTests(unittest.TestCase):
    def test_pins_match_the_working_tree(self):
        self.assertEqual(sha_path(CONTRACT), CONTRACT_5000_SHA)
        self.assertEqual(sha_path(DATA_BINDING), DATA_BINDING_SHA)
        self.assertEqual(sha_path(SOURCE_MANIFEST), SOURCE_MANIFEST_SHA)
        self.assertEqual(gate.source_manifest_canonical_sha(SOURCE_MANIFEST),
                         SOURCE_MANIFEST_CANONICAL_SHA)
        self.assertEqual(sha_path(ROOT / 'research/pi0_min_train_20261021/'
                                       'science_train_v1/engine.py'), ENGINE_SHA)

    def test_5000_profile_switches_contract_and_schedule(self):
        bundle = load_gate(CONTRACT, DATA_BINDING, SOURCE_MANIFEST)
        profile = resolve_profile(5000, CONTRACT, gate=bundle)
        self.assertEqual(profile.kind, 'PARAM_5000')
        self.assertEqual(profile.updates, 5000)
        self.assertEqual(profile.schedule, (0, 250, 500, 1000, 2000, 3000, 4000, 5000))
        self.assertTrue(profile.resume_supported)
        legacy = resolve_profile(250, CONTRACT_250)
        self.assertEqual(legacy.kind, 'LEGACY_250')
        self.assertEqual(legacy.schedule, (0, 125, 250))
        self.assertFalse(legacy.resume_supported)

    def test_engine_hash_is_unchanged(self):
        record = check_engine(ROOT, source_manifest_path=SOURCE_MANIFEST)
        self.assertEqual(record['status'], 'UNCHANGED')
        self.assertEqual(record['source_manifest_status'], 'MATCHES_PINNED_RECORD')
        self.assertEqual(record['engine_sha256'], ENGINE_SHA)
        self.assertTrue(all(row['status'] == 'UNCHANGED' for row in record['files']))

    def test_schedule_generation_and_bad_steps_are_refused(self):
        bundle = load_gate(CONTRACT, DATA_BINDING, SOURCE_MANIFEST)
        profile = resolve_profile(5000, CONTRACT, gate=bundle)
        self.assertEqual(parse_schedule(None, profile), profile.schedule)
        self.assertEqual(parse_schedule('0,250,500,1000,2000,3000,4000,5000', profile),
                         profile.schedule)
        for text in ('0,250,500,1000,2000,3000,4000', '0,250,500,1000,2000,3000,4000,5001',
                     '0,250,250,500,1000,2000,3000,4000,5000', '0,500,1000,2000,3000,4000,5000',
                     '-1,0,250,500,1000,2000,3000,4000,5000', '0,250,500,1000,2000,3000,4000,5000,6000',
                     '0,250,500,1000,2000,3000,4000,abc'):
            with self.assertRaises(ValueError, msg=text):
                parse_schedule(text, profile)
        legacy = resolve_profile(250, CONTRACT_250)
        self.assertEqual(parse_schedule(None, legacy), (0, 125, 250))
        with self.assertRaises(ValueError):
            parse_schedule('0,250', legacy)

    def test_evaluation_caps_follow_the_eight_point_schedule(self):
        bundle = load_gate(CONTRACT, DATA_BINDING, SOURCE_MANIFEST)
        caps = evaluation_caps(bundle, bundle.schedule)
        self.assertEqual(caps['episodes_total'], 96)
        self.assertEqual(caps['evaluation_resets'], 97)
        self.assertEqual(caps['declared_by_contract']['episodes'], 108)

    def test_plan_5000_is_never_downgraded(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'plan.json'
            args = [sys.executable, '-B', '-m',
                    'research.pi0_modelscope_formal_20261031_5000', 'plan',
                    '--updates', '5000', '--contract', str(CONTRACT),
                    '--data-binding', str(DATA_BINDING),
                    '--source-manifest', str(SOURCE_MANIFEST),
                    '--root', str(ROOT), '--output', str(output)]
            done = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            record = json.loads(output.read_text(encoding='utf8'))
            self.assertEqual(record['requested_updates'], 5000)
            self.assertEqual(record['effective_updates'], 5000)
            self.assertEqual(record['contract']['sha256'], CONTRACT_5000_SHA)
            self.assertEqual(record['checkpoint_schedule'], [0, 250, 500, 1000, 2000, 3000, 4000, 5000])
            self.assertEqual(record['engine']['status'], 'UNCHANGED')
            assert_not_downgraded(record)
            downgraded = dict(record, effective_updates=250)
            with self.assertRaises(ValueError):
                assert_not_downgraded(downgraded)

    def test_5000_with_250_contract_and_dropped_saves_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'plan.json'
            base = [sys.executable, '-B', '-m',
                    'research.pi0_modelscope_formal_20261031_5000', 'plan',
                    '--updates', '5000', '--data-binding', str(DATA_BINDING),
                    '--source-manifest', str(SOURCE_MANIFEST), '--root', str(ROOT),
                    '--output', str(output)]
            wrong_contract = subprocess.run(base + ['--contract', str(CONTRACT_250)],
                                            cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(wrong_contract.returncode, 0)
            self.assertFalse(output.exists())
            dropped = subprocess.run(base + ['--contract', str(CONTRACT),
                                             '--checkpoint-schedule', '0,5000'],
                                     cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertNotEqual(dropped.returncode, 0)
            self.assertFalse(output.exists())
            legacy_with_5000 = subprocess.run(
                [sys.executable, '-B', '-m',
                 'research.pi0_modelscope_formal_20261031_5000', 'plan',
                 '--updates', '250', '--contract', str(CONTRACT), '--root', str(ROOT),
                 '--output', str(output)], cwd=ROOT, capture_output=True, text=True,
                timeout=120)
            self.assertNotEqual(legacy_with_5000.returncode, 0)
            self.assertFalse(output.exists())


class StateTests(unittest.TestCase):
    def test_resume_state_round_trip_and_no_replayed_updates(self):
        updates, schedule = 6, (0, 3, 6)
        with tempfile.TemporaryDirectory() as tmp:
            identity = fake_identity(updates)
            source = fake_source(identity)
            checkpoints, provider, scheduler = build_checkpoints(tmp, identity, updates)
            runroot = Path(tmp) / 'run'
            data, backend = FakeData(identity), FakeBackend()
            first = train(runroot / 'training', backend, data, checkpoints, updates=updates,
                          schedule=schedule, identity=identity, source_manifest=source,
                          stop_requested=lambda: backend.step >= 3,
                          enforce_real_types=False)
            self.assertEqual(first['status'], 'PAUSED_DURABLE')
            self.assertEqual(first['step'], 3)
            latest = checkpoints.latest()
            self.assertIsNotNone(latest)
            self.assertEqual(latest['step'], 3)
            saved = latest['payload']
            self.assertEqual(saved['config'], identity)
            self.assertEqual(saved['source_manifest']['sha256'], identity['source_manifest_sha256'])
            self.assertEqual(saved['counts']['updates'], 3)
            self.assertEqual(len(saved['metrics']), 3)
            # The pause happens after the scheduled step-3 save; both exist, and the
            # pause must not add a new scientific curve point.
            scheduled_steps = [row['step'] for row in checkpoints.scheduled(schedule)]
            self.assertEqual(scheduled_steps, [3])
            self.assertTrue(any(row['role'] == 'pause_recovery'
                                for row in checkpoints.receipts()))
            data2, backend2 = FakeData(identity), FakeBackend()
            errors = ErrorCounter()
            second = train(runroot / 'training', backend2, data2, checkpoints, updates=updates,
                           schedule=schedule, identity=identity, source_manifest=source,
                           resume=dict(saved, _receipt_path=latest['receipt_path']),
                           errors=errors, enforce_real_types=False)
            self.assertEqual(second['status'], 'TRAINING_DURABLE')
            self.assertEqual(second['step'], 6)
            self.assertEqual(backend2.step, 6)
            self.assertEqual(data2.n, 6)
            self.assertEqual(len(checkpoints.latest()['payload']['metrics']), 6)
            self.assertEqual(errors.count, 0)
            # No duplicate metric rows after the restart.
            records = [json.loads(line) for line in
                       (runroot / 'training' / 'METRICS.jsonl').read_text().splitlines()
                       if line.strip()]
            self.assertEqual([record['update'] for record in records], [1, 2, 3, 4, 5, 6])
            self.assertTrue(all('train_loss' in record and 'lr' in record and
                                'grad_norm' in record and 'throughput' in record and
                                'peak_mem' in record and 'error_count' in record and
                                'sample' in record for record in records))
            self.assertTrue(all(record['sample']['episode_id'] for record in records))

    def test_resume_refuses_changed_config_source_contract(self):
        updates, schedule = 6, (0, 3, 6)
        with tempfile.TemporaryDirectory() as tmp:
            identity = fake_identity(updates)
            source = fake_source(identity)
            checkpoints, provider, scheduler = build_checkpoints(tmp, identity, updates)
            runroot = Path(tmp) / 'run'
            backend, data = FakeBackend(), FakeData(identity)
            train(runroot / 'training', backend, data, checkpoints, updates=updates,
                  schedule=schedule, identity=identity, source_manifest=source,
                  stop_requested=lambda: backend.step >= 3, enforce_real_types=False)
            latest = checkpoints.latest()
            saved = latest['payload']
            changed_config = copy.deepcopy(saved)
            changed_config['config']['config_sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                checkpoints.validate(changed_config)
            changed_source = copy.deepcopy(saved)
            changed_source['source_manifest']['sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                checkpoints.validate(changed_source)
            other_identity = fake_identity(updates, scientific_contract_sha256='0' * 64)
            other = CheckpointsV2(Path(tmp) / 'checkpoints', other_identity, REAL, provider,
                                  scheduler, serializer=JsonSerializer())
            with self.assertRaises(ValueError):
                other.load(latest['receipt_path'])
            other_source_identity = fake_identity(updates, source_manifest_sha256='0' * 64)
            other_source = CheckpointsV2(Path(tmp) / 'checkpoints', other_source_identity, REAL,
                                         provider, scheduler, serializer=JsonSerializer())
            with self.assertRaises(ValueError):
                other_source.load(latest['receipt_path'])

    def test_failed_update_is_counted_and_not_replayed(self):
        updates, schedule = 3, (0, 3)
        with tempfile.TemporaryDirectory() as tmp:
            identity = fake_identity(updates)
            source = fake_source(identity)
            checkpoints, provider, scheduler = build_checkpoints(tmp, identity, updates)
            runroot = Path(tmp) / 'run'
            errors = ErrorCounter()
            with self.assertRaises(ValueError):
                train(runroot / 'training', FailingBackend(), FakeData(identity), checkpoints,
                      updates=updates, schedule=schedule, identity=identity,
                      source_manifest=source, errors=errors, enforce_real_types=False)
            self.assertEqual(errors.count, 1)
            failed = json.loads((runroot / 'training' / 'FAILED.json').read_text())
            self.assertEqual(failed['error_count'], 1)
            self.assertEqual(failed['step'], 1)
            records = [json.loads(line) for line in
                       (runroot / 'training' / 'METRICS.jsonl').read_text().splitlines()
                       if line.strip()]
            self.assertEqual([record['update'] for record in records], [1])
            self.assertEqual(records[0]['error_count'], 0)

    def test_crash_leftovers_are_finished_or_archived(self):
        updates, schedule = 6, (0, 3, 6)
        with tempfile.TemporaryDirectory() as tmp:
            identity = fake_identity(updates)
            source = fake_source(identity)
            checkpoints, provider, scheduler = build_checkpoints(tmp, identity, updates)
            runroot = Path(tmp) / 'run'
            backend, data = FakeBackend(), FakeData(identity)
            train(runroot / 'training', backend, data, checkpoints, updates=updates,
                  schedule=schedule, identity=identity, source_manifest=source,
                  stop_requested=lambda: backend.step >= 3, enforce_real_types=False)
            pause = next(row for row in checkpoints.receipts()
                         if row['role'] == 'pause_recovery')
            commit_sha = pause['receipt']['sha256']
            receipt_path = Path(pause['receipt_path'])
            local_path = receipt_path.with_name(
                receipt_path.name.replace('.COMMITTED.json', '.LOCAL.json'))
            receipt_path.unlink()
            partial = checkpoints.root / 'step0999.pending'
            partial.write_bytes(b'partial')
            unprovable = checkpoints.root / 'step0998.pt'
            unprovable.write_bytes(b'unprovable')
            recovery = checkpoints.recover_incomplete()
            self.assertEqual(len(recovery['recovered']), 1)
            self.assertTrue(receipt_path.is_file())
            checked, _ = checkpoints.check(receipt_path)
            self.assertEqual(checked['sha256'], commit_sha)
            self.assertGreaterEqual(len(recovery['orphaned']), 2)
            self.assertTrue(local_path.is_file())
            self.assertTrue(any('step0998.pt.orphan.' in row['orphan']
                                for row in recovery['orphaned']))
            self.assertTrue(any('step0999.pending.orphan.' in row['orphan']
                                for row in recovery['orphaned']))


class ReportingTests(unittest.TestCase):
    def test_indexes_are_bytes_and_sha_and_final_result_is_a_skeleton(self):
        updates, schedule = 6, (0, 3, 6)
        with tempfile.TemporaryDirectory() as tmp:
            identity = fake_identity(updates)
            source = fake_source(identity)
            checkpoints, provider, scheduler = build_checkpoints(tmp, identity, updates)
            runroot = Path(tmp) / 'run'
            backend, data = FakeBackend(), FakeData(identity)
            train(runroot / 'training', backend, data, checkpoints, updates=updates,
                  schedule=schedule, identity=identity, source_manifest=source,
                  enforce_real_types=False)
            paths = write_all(runroot, schedule, identity=identity, source_manifest=source)
            self.assertTrue(Path(paths['training_ledger']).is_file())
            self.assertTrue(Path(paths['checkpoint_index']).is_file())
            self.assertTrue(Path(paths['final_result']).is_file())
            output = json.loads(Path(paths['output_index']).read_text())
            self.assertNotIn('OUTPUT_INDEX.json', [row['path'] for row in output['entries']])
            metrics_entry = next(row for row in output['entries']
                                 if row['path'] == 'training/METRICS.jsonl')
            actual = (runroot / 'training' / 'METRICS.jsonl').read_bytes()
            self.assertEqual(metrics_entry['bytes'], len(actual))
            self.assertEqual(metrics_entry['sha256'], hashlib.sha256(actual).hexdigest())
            final = Path(paths['final_result']).read_text(encoding='utf8')
            self.assertIn('TBD', final)
            self.assertIn('Primary endpoint (final-5000 paired completion count): TBD', final)
            self.assertIn('| 0 |', final)
            ledger = json.loads(Path(paths['training_ledger']).read_text())
            self.assertEqual(ledger['status'], 'TRAINING_DURABLE')
            self.assertEqual(ledger['metrics_summary']['n'], 6)


class PreflightTests(unittest.TestCase):
    def test_validation_curve_keeps_missing_points_and_never_imputes(self):
        rows = [
            dict(episode_id='2036306000:home', root=2036306000, condition='home',
                 status='VALID_SUCCESS', success=True, reason=None,
                 action_error=dict(final_dxy=0.01, final_yaw_deg=1.0, min_dxy=0.008,
                                   controls_completed=120, queries=20),
                 model_sha256='a' * 64, config_sha256='b' * 64, result_sha256='c' * 64),
            dict(episode_id='2036306000:target_x_p030', root=2036306000,
                 condition='target_x_p030', status='VALID_FAILURE', success=False,
                 reason='ENVELOPE_REFUSAL',
                 action_error=dict(final_dxy=0.4, final_yaw_deg=20.0, min_dxy='UNAVAILABLE',
                                   controls_completed=3, queries=2),
                 model_sha256='a' * 64, config_sha256='b' * 64, result_sha256='d' * 64)]
        sealed = dict(endpoint='eval_step0000', step=0, n=2, rows=rows, successes=1,
                      statuses={'VALID_SUCCESS': 1, 'VALID_FAILURE': 1}, paired_initial=True,
                      model_sha256='a' * 64, config_sha256='b' * 64,
                      identity_sha256='e' * 64, completed_epoch=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            runroot = Path(tmp) / 'run'
            unit = runroot / 'eval_step0000'
            unit.mkdir(parents=True)
            # The unsealed copy disagrees; the sealed COMMITTED payload must win.
            (unit / 'RESULT.json').write_text(json.dumps(dict(sealed, successes=99)), encoding='utf8')
            (unit / 'COMMITTED.json').write_text(json.dumps({'result': sealed}), encoding='utf8')
            (runroot / 'eval_step0250').mkdir()
            json_path, csv_path = write_validation_curve(runroot, (0, 250, 500))
            curve = json.loads(json_path.read_text(encoding='utf8'))
            self.assertEqual([point['eval_status'] for point in curve['points']],
                             ['COMMITTED', 'INCOMPLETE_RETAINED', 'NOT_RUN'])
            self.assertEqual(curve['points'][0]['successes'], 1)
            self.assertEqual(curve['points'][0]['denominator'], 2)
            self.assertEqual(curve['points'][0]['statuses'], {'VALID_SUCCESS': 1, 'VALID_FAILURE': 1})
            self.assertEqual(curve['points'][1]['denominator'], 0)
            self.assertEqual(curve['selection_rule'], 'FINAL_5000_ONLY')
            failure = curve['points'][0]['rows'][1]
            self.assertEqual(failure['min_dxy_m'], 'UNAVAILABLE')
            self.assertEqual(failure['status'], 'VALID_FAILURE')
            lines = csv_path.read_text(encoding='utf8').splitlines()
            self.assertEqual(lines[0].split(',')[0:3], ['step', 'endpoint', 'eval_status'])
            self.assertEqual(len(lines), 5)  # header + 2 episodes + one summary row per empty point
            self.assertIn('2036306000:home', lines[1])
            self.assertIn('INCOMPLETE_RETAINED', lines[3])
            self.assertIn('NOT_RUN', lines[4])
            self.assertNotIn('NaN', csv_path.read_text(encoding='utf8'))

    def test_measured_values_are_compared_and_unavailable_is_not_green(self):
        from research.pi0_modelscope_formal_20261031_5000 import preflight
        bundle = load_gate(CONTRACT, DATA_BINDING, SOURCE_MANIFEST)
        problems = []
        row = preflight._compare_file(problems, {}, 'base_model', 'base',
                                      bundle.base_bytes, bundle.base_sha)
        self.assertEqual(row['status'], 'UNAVAILABLE')
        self.assertTrue(problems)
        measured = {'files': {'gate_files': {
            'CONTRACT_5000.json': {'bytes': CONTRACT.stat().st_size,
                                   'sha256': sha_path(CONTRACT)},
            'DATA_BINDING.json': {'bytes': DATA_BINDING.stat().st_size,
                                  'sha256': sha_path(DATA_BINDING)},
            'SOURCE_MANIFEST.json': {'bytes': SOURCE_MANIFEST.stat().st_size,
                                     'sha256': sha_path(SOURCE_MANIFEST)}}}}
        rows = preflight._gate_file_checks([], measured)
        self.assertTrue(all(row['status'] == 'MATCH' for row in rows))

    def test_budget_is_fit_or_over_from_measured_costs(self):
        from research.pi0_modelscope_formal_20261031_5000 import preflight
        bundle = load_gate(CONTRACT, DATA_BINDING, SOURCE_MANIFEST)
        fit = preflight.budget_fit(bundle, {}, dict(per_update_seconds=1,
                                                    per_eval_seconds=10,
                                                    lease_seconds=28800,
                                                    source='test'))
        self.assertEqual(fit['status'], 'MEASURED_FIT')
        over = preflight.budget_fit(bundle, {}, dict(per_update_seconds=10,
                                                     per_eval_seconds=10,
                                                     lease_seconds=28800,
                                                     source='test'))
        self.assertEqual(over['status'], 'MEASURED_OVER')
        unavailable = preflight.budget_fit(bundle, {}, None)
        self.assertEqual(unavailable['status'], 'UNAVAILABLE')


if __name__ == '__main__':
    unittest.main(verbosity=2)
