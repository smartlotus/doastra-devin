"""Synthetic evidence/transaction tests; no simulator, model, network or raw archive.

The real serving history codec is used. Only native integration/restore and the
environment are replaced with deterministic numerical doubles.
"""
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PACKAGE = '_recovery_synthetic_tests'
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(ROOT/'research/ab_b')]
sys.modules[PACKAGE] = pkg
spec = importlib.util.spec_from_file_location(PACKAGE+'.replay', HERE/'replay.py')
r = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = r
spec.loader.exec_module(r)


def frame(step):
    value = {name: np.full((224, 224, 3), step % 251, np.uint8) for name in r.CAMERAS}
    value.update({name: float(step+i)/100 for i, name in enumerate(r.STATE_NAMES)})
    return value


def identity(step):
    return r.prepare_history(frame(max(0, step-1)), frame(step),
                             previous_step=max(0, step-1), current_step=step)[1]


def integration(env, _):
    return np.array([env.current_step, env.data.time], dtype=np.float64)


class Env:
    def __init__(self):
        self.current_step = 0
        self.max_steps = 1000
        self.sign_body = self.mocap_id = 0
        self.model = types.SimpleNamespace(opt=types.SimpleNamespace(timestep=.002),
            body_pos=np.zeros((1, 3)), body_quat=np.array([[1., 0, 0, 0]]))
        self.calls = []
        self.corrupt_at = self.raise_at = None
        self.reset(seed=r.ROOTS[0][1])
        self.calls.clear()

    def reset(self, seed):
        self.current_step = 0
        self.end, self.status = next((x[4], x[3]) for x in r.ROOTS if x[1] == seed)
        self.data = types.SimpleNamespace(time=0., qpos=np.zeros(1), qvel=np.zeros(1),
            act=np.zeros(0), ctrl=np.zeros(1), mocap_pos=np.zeros((1, 3)),
            mocap_quat=np.array([[1., 0, 0, 0]]), qacc_warmstart=np.zeros(1))
        self.calls.append(('reset', seed))
        return frame(0), {}

    def step(self, action):
        self.calls.append(('step', self.current_step+1))
        if self.current_step+1 == self.raise_at:
            raise RuntimeError('synthetic native failure')
        self.current_step += 1
        self.data.time = self.current_step*.1
        self.data.mocap_pos[0, :2] = action
        success = self.current_step == self.end and self.status == 'SUCCESS'
        obs = frame(self.current_step)
        if self.current_step == self.corrupt_at:
            obs['cam_top'][0, 0, 0] ^= 1
        return obs, 0., success, self.current_step == 1000, {'dxy': .01 if success else .1, 'dyaw': 0.}


def restore(env, _, packet, *, binding):
    meta = json.loads(packet['metadata'].item())
    assert binding == meta['binding']
    env.current_step = meta['step']
    env.data.time = env.current_step*.1
    env.calls.append(('restore', env.current_step))
    return [frame(env.current_step-1), frame(env.current_step)], packet['pending'], meta


def pose_match(*args, **kwargs):
    return False, .1, 0.


def dumps(value):
    return json.dumps(value, allow_nan=False).encode()


def make_tar(members, *, extra=None, omit=None):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.USTAR_FORMAT) as tar:
        for name, raw in list(members.items()) + (extra or []):
            if name == omit:
                continue
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    raw = buffer.getvalue()
    archive = dict(r.proof(raw), members=[dict(path=name, **r.proof(data)) for name, data in members.items()])
    return raw, archive


def fixture():
    """All four original clocks/inventories, but wholly invented pixels/states."""
    members, roots, rows = {}, [], []
    for expected in r.ROOTS:
        name, seed, cut, status, end, full, partial = expected
        env = Env()
        env.reset(seed)
        physical = r.physical_reset_sha(env)
        root = dict(root_id=name, reset_seed=seed, cut_after_executed_control=cut,
                    physical_root_sha256=physical, teacher_query_seed=123)
        roots.append(root)
        reset_event = dict(kind='reset', step=0, physical_root_sha256=physical,
            observation_sha256=identity(0), integration_sha256=r.array_sha(integration(env, None)),
            dxy_m=.1, yaw_deg=0., initially_successful=False)
        native = np.array([1, 2, 3], np.uint8)
        meta = dict(schema='ab-b-so100-native-cut-v1', binding=r.SOURCE_CONTRACT,
                    step=cut, horizon=1000, query_rng=123, input_sha256=identity(cut),
                    native_sha256=r.array_sha(native))
        packet = dict(metadata=np.asarray(json.dumps(meta)), mjdata=native,
            integration=np.array([cut, cut*.1], np.float64), body_pos=env.model.body_pos,
            body_quat=env.model.body_quat, pending=np.empty((0, 2), np.float32),
            joints=np.array([[frame(t)[n] for n in r.STATE_NAMES] for t in (cut-1, cut)], np.float64))
        packet.update({n: np.stack([frame(cut-1)[n], frame(cut)[n]]) for n in r.CAMERAS})
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **packet)
        npz = buffer.getvalue()
        row = dict(root_id=name, cut_after_executed_control=cut, physical_root_sha256=physical,
            fte_replay_status='EXACT_ARCHIVED_REPLAY', teacher_status=status,
            teacher_last_control=end, pending=None, failure=None, cut_sha256=r.proof(npz)['sha256'],
            cut_input_sha256=identity(cut))
        events = [reset_event]
        for step in range(1, 1001):
            events.append(dict(kind='control', step=step))
            if step == cut:
                events[-1].update(observation_sha256=identity(cut),
                    integration_sha256=r.array_sha(packet['integration']), success=False, truncated=False)
                events.append(dict(kind='branch', arm='fte6', step=cut,
                    cut_sha256=row['cut_sha256'], input_sha256=identity(cut)))
        events.append(dict(kind='terminal', arm='fte6', step=1000, status='TIMEOUT'))
        events.append(dict(kind='branch', arm='ddim25', step=cut,
            cut_sha256=row['cut_sha256'], input_sha256=identity(cut)))
        for cursor in range(cut, end, 6):
            raw = np.tile(np.array([.2, .02], np.float32), (16, 1))
            events.append(dict(kind='query', step=cursor, seed=123+cursor,
                eligible_lanes=min(6, 1000-cursor), raw=raw.tolist(), raw_sha256=r.array_sha(raw),
                served_sha256=r.array_sha(raw[1:7]), observation_sha256=identity(cursor)))
            for step in range(cursor+1, min(cursor+6, end)+1):
                success = step == end and status == 'SUCCESS'
                events.append(dict(kind='control', step=step, action=raw[1].tolist(),
                    success=success, truncated=step == 1000, dxy_m=.01 if success else .1, yaw_deg=0.,
                    observation_sha256=identity(step),
                    integration_sha256=r.array_sha(np.array([step, step*.1], np.float64))))
        events.append(dict(kind='terminal', arm='ddim25', step=end, status=status))
        trace = b'\n'.join(dumps(event) for event in events)
        row['trace_sha256'] = r.proof(trace)['sha256']
        rows.append(row)
        members[name+'_CUT.npz'] = npz
        members[name+'_DIAGNOSTIC.json'] = dumps(row)
        members[name+'_DIAGNOSTIC_TRACE.jsonl'] = trace
    counts = dict(controls=999)  # Source dose is not this new replay's dose.
    compact = dict(contract_id=r.SOURCE_CONTRACT, shard=1, episodes=rows, counts=counts, pending=None)
    terminal = dict(compact, diagnostic_type='student_state_correction',
                    planned_root_ids=[x[0] for x in r.ROOTS], started_uncommitted_roots=[],
                    not_run_roots=[], failure=None, automatic_replay=False)
    members.update({'SHARD_RESULT.json': dumps(compact), 'TERMINAL.json': dumps(terminal),
                    'LEDGER.json': dumps(dict(contract_id=r.SOURCE_CONTRACT, counts=counts, pending=None))})
    raw, archive = make_tar(members)
    spec = dict(contract_id='synthetic-new-contract', execution_enabled=True, action_bounds_m=r.BOUNDS,
                roots=roots, limits=r.LIMITS.copy(), output_cap_bytes=48*1024**2,
                recovery_source=dict(contract_id=r.SOURCE_CONTRACT,
                    archive=archive, compute=dict(kernel_id=144438237, version=1)))
    return spec, raw, members


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, cls.raw, cls.members = fixture()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='recovery_synthetic_', dir=ROOT.parent)
        self.output = Path(self.temp.name)
        self.env = Env()
        self.patches = [patch.object(r, 'SOURCE_BYTES', len(self.raw)),
                        patch.object(r, 'SOURCE_SHA', r.proof(self.raw)['sha256']),
                        patch.object(r, 'integration', integration), patch.object(r, 'restore', restore)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def run_replay(self, *, spec=None, raw=None, guard=lambda: None):
        return r.run(spec or self.spec, self.raw if raw is None else raw,
                     self.output, self.env, None, pose_match, guard)

    def ledger(self):
        return json.loads((self.output/'LEDGER.json').read_bytes())

    def test_complete_four_roots_exact_windows_partial_labels_and_receipts(self):
        result = self.run_replay()
        self.assertEqual(result['status'], 'COMPLETE', result['failure'])
        self.assertEqual(result['counts'], r.LIMITS)
        self.assertEqual(result['counts'], result['returned_counts'])
        self.assertEqual(result['counts'], result['attempted_counts'])
        self.assertEqual((result['full_windows'], result['original_queries'], result['partial_terminal_queries']), (354, 358, 4))
        self.assertEqual(result['committed_controls'], 2140)
        self.assertEqual(self.ledger()['committed_root_ids'], [x[0] for x in r.ROOTS])
        self.assertFalse(result['training_qualified'])
        self.assertEqual(result['model_calls'], 0)
        for row, expected in zip(result['roots'], r.ROOTS):
            path = self.output/row['artifact']['path']
            self.assertEqual(r.proof(path.read_bytes()), {k: row['artifact'][k] for k in ('bytes', 'sha256')})
            receipt = json.loads((self.output/(row['root_id']+'_RECOVERY.json')).read_bytes())
            self.assertEqual(receipt, row)
            self.assertEqual(row['partial_terminal_controls'], expected[-1])
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(data['actions'].shape, (expected[5], 6, 2))
                self.assertEqual(data['actions'].dtype, np.float32)
                self.assertEqual(data['cam_top'].shape, (expected[5], 2, 224, 224, 3))
                self.assertEqual(data['steps'].tolist(), list(range(expected[2], expected[2]+6*expected[5], 6)))
                self.assertEqual(data['input_sha256'][0], identity(expected[2]))
                # Decision input has only past/current pixels, no future target frame.
                self.assertEqual(int(data['cam_top'][0, 0, 0, 0, 0]), (expected[2]-1) % 251)
        self.assertFalse(list(self.output.glob('*.pending')))

    def test_returned_mismatch_is_charged_and_stops_first_control(self):
        self.env.corrupt_at = 235
        result = self.run_replay()
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertEqual((result['counts']['controls'], result['returned_counts']['controls'], result['attempted_counts']['controls']), (0, 1, 1))
        self.assertTrue(result['pending']['returned'])
        self.assertEqual([x for x in self.env.calls if x[0] == 'step'], [('step', 235)])
        self.assertEqual(result['roots'], [])
        self.assertEqual(result['committed_controls'], 0)
        self.assertFalse(list(self.output.glob('*_RECOVERED.npz')))

    def test_native_exception_keeps_unreturned_reservation(self):
        self.env.raise_at = 235
        result = self.run_replay()
        self.assertEqual((result['counts']['controls'], result['returned_counts']['controls'], result['attempted_counts']['controls']), (0, 0, 1))
        self.assertFalse(result['pending']['returned'])
        self.assertEqual(result['attempted_counts']['physics_steps'], 50)

    def test_stop_preserves_complete_root_and_never_starts_second_reset(self):
        def guard():
            if (self.output/'b02ag-r02_RECOVERY.json').exists():
                raise RuntimeError('synthetic STOP at committed root')
        result = self.run_replay(guard=guard)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertEqual(result['committed_root_ids'], ['b02ag-r02'], result['failure'])
        self.assertEqual(result['full_windows'], 49)
        self.assertEqual(result['counts']['controls'], 297)
        self.assertEqual(result['counts']['resets'], 1)
        self.assertEqual(len(list(self.output.glob('*_RECOVERY.json'))), 1)

    def test_receipt_failure_does_not_accept_lone_complete_npz(self):
        original = r.os.replace
        def failing(source, path):
            if path.name.endswith('_RECOVERY.json'):
                raise OSError('synthetic receipt commit failure')
            return original(source, path)
        with patch.object(r.os, 'replace', failing):
            result = self.run_replay()
        self.assertEqual(result['counts']['controls'], 297)
        self.assertEqual(result['committed_controls'], 0)
        self.assertEqual(self.ledger()['committed_root_ids'], [])
        self.assertEqual(len(list(self.output.glob('*_RECOVERED.npz'))), 1)
        self.assertFalse(list(self.output.glob('*_RECOVERY.json')))
        self.assertEqual(len(list(self.output.glob('*_RECOVERY.json.pending'))), 1)

    def test_output_cap_rejects_before_root_commit(self):
        spec = copy.deepcopy(self.spec)
        spec['output_cap_bytes'] = 1
        result = self.run_replay(spec=spec)
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertIn('output cap', result['failure']['message'])
        self.assertEqual(result['committed_controls'], 0)
        self.assertFalse(list(self.output.glob('*_RECOVERY.json')))
        self.assertFalse(list(self.output.glob('*_RECOVERED.npz')))

    def test_ledger_refresh_failure_retains_already_atomic_root_receipt(self):
        original = r.ReplayLedger.write
        def failing(ledger):
            if ledger.committed_roots:
                raise OSError('synthetic post-receipt ledger refresh failure')
            return original(ledger)
        with patch.object(r.ReplayLedger, 'write', failing):
            result = self.run_replay()
        self.assertEqual(result['status'], 'INCOMPLETE')
        self.assertEqual(result['committed_root_ids'], ['b02ag-r02'], result['failure'])
        self.assertEqual(result['committed_controls'], 297)
        self.assertEqual(len(list(self.output.glob('*_RECOVERY.json'))), 1)
        self.assertEqual(result['counts']['resets'], 1)

    def test_no_automatic_replay_of_existing_writer(self):
        self.run_replay(raw=b'wrong archive')
        before = (self.output/'LEDGER.json').read_bytes()
        with self.assertRaisesRegex(r.InvalidEvidence, 'explicit reconciliation'):
            self.run_replay()
        self.assertEqual((self.output/'LEDGER.json').read_bytes(), before)
        self.assertEqual(self.env.calls, [])

    def test_archive_digest_inventory_duplicate_paths_and_expansion(self):
        with self.assertRaisesRegex(r.InvalidEvidence, 'full archive bytes'):
            r.read_archive(self.raw+b'x', self.spec['recovery_source']['archive'])
        for extra, omit in [([('../escape', b'x')], None),
                            ([('LEDGER.json', self.members['LEDGER.json'])], None),
                            (None, 'TERMINAL.json')]:
            raw, archive = make_tar(self.members, extra=extra, omit=omit)
            with self.subTest(extra=extra and extra[0][0], omit=omit), self.assertRaises(r.InvalidEvidence):
                r.read_archive(raw, archive)
        archive = copy.deepcopy(self.spec['recovery_source']['archive'])
        archive['members'][0]['bytes'] = 33*1024**2
        with self.assertRaisesRegex(r.InvalidEvidence, 'expansion'):
            r.read_archive(self.raw, archive)
        archive = copy.deepcopy(self.spec['recovery_source']['archive'])
        archive['members'][0]['sha256'] = '0'*64
        with self.assertRaisesRegex(r.InvalidEvidence, 'member digest'):
            r.read_archive(self.raw, archive)

    def test_inconsistent_terminal_ledger_rejected_before_native_work(self):
        members = self.members.copy()
        ledger = json.loads(members['LEDGER.json'])
        ledger['pending'] = {'operation': 'unfinished'}
        members['LEDGER.json'] = dumps(ledger)
        with self.assertRaisesRegex(r.InvalidEvidence, 'terminal/ledger'):
            r.source_summary(members)
        result = self.run_replay(raw=b'not source')
        self.assertEqual(result['attempted_counts'], dict.fromkeys(r.LIMITS, 0))
        self.assertEqual(self.env.calls, [])

    def test_cut_hash_clock_and_pixels_are_bound(self):
        rows = r.source_summary(self.members)
        for field, value in [('cut_sha256', '0'*64), ('cut_input_sha256', '0'*64),
                             ('physical_root_sha256', '0'*64), ('teacher_last_control', 532)]:
            row = dict(rows[0], **{field: value})
            members = self.members.copy()
            members['b02ag-r02_DIAGNOSTIC.json'] = dumps(row)
            with self.subTest(field=field), self.assertRaises(r.InvalidEvidence):
                r.archived_root(members, self.spec['roots'][0], row, r.ROOTS[0])

    def test_bad_cut_arrays_and_zip_expansion_rejected(self):
        packet, _, _ = r.cut_packet(self.members['b02ag-r02_CUT.npz'])
        for key, value in [('joints', np.full((2, 5), np.nan)),
                            ('pending', np.zeros((1, 2), np.float32)),
                            ('cam_top', np.zeros((2, 1, 1, 3), np.uint8))]:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **dict(packet, **{key: value}))
            with self.subTest(key=key), self.assertRaises(r.InvalidEvidence):
                r.cut_packet(buffer.getvalue())
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
            for i in range(9):
                archive.writestr(str(i)+'.npy', b'0'*(1024**2))
        with self.assertRaisesRegex(r.InvalidEvidence, 'expansion'):
            r.cut_packet(buffer.getvalue())

    def test_teacher_queue_rejects_clock_raw_action_partial_and_terminal_drift(self):
        trace = [json.loads(x) for x in self.members['b02ag-r02_DIAGNOSTIC_TRACE.jsonl'].splitlines()]
        start = next(i for i, x in enumerate(trace) if x['kind'] == 'branch' and x['arm'] == 'ddim25')+1
        events = trace[start:]
        blocks = r.teacher_blocks(events, cut=234, end=531, status='SUCCESS')
        self.assertEqual((len(blocks), sum(b['full'] for b in blocks), len(blocks[-1]['controls'])), (50, 49, 3))
        mutations = [lambda x: x[0].update(step=233), lambda x: x[0].update(raw_sha256='0'*64),
                     lambda x: x[1].update(action=[.9, .02]), lambda x: x[1].update(success=True),
                     lambda x: x[1].update(truncated=True), lambda x: x.pop(2),
                     lambda x: x[-1].update(status='TIMEOUT'), lambda x: x[0]['raw'][0].__setitem__(0, float('nan'))]
        for index, mutation in enumerate(mutations):
            changed = copy.deepcopy(events)
            mutation(changed)
            with self.subTest(index=index), self.assertRaises(r.InvalidEvidence):
                r.teacher_blocks(changed, cut=234, end=531, status='SUCCESS')

    def test_reservation_cap_and_array_capacity_precede_effect_or_allocation(self):
        ledger = r.ReplayLedger(self.output, self.spec, lambda: None)
        ledger.attempted_counts['controls'] = 2140
        with self.assertRaisesRegex(r.InvalidEvidence, 'budget exhausted'):
            ledger.reserve('over cap', controls=1, physics_steps=50)
        self.assertIsNone(ledger.pending)
        with patch.object(r.np, 'empty', side_effect=AssertionError('must reject before allocation')):
            with self.assertRaisesRegex(r.InvalidEvidence, 'capacity'):
                r.replay_blocks(self.env, None, ledger, None, [], expected_windows=10**9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
