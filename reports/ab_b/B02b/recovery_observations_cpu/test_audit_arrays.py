"""Synthetic independent audit tests; no replay import, physics or network."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


a = load('independent_array_audit_tests', HERE/'audit_arrays.py')
serving = load('independent_array_audit_serving_tests', ROOT/'research/ab_b/serving.py')


def dumps(value):
    return json.dumps(value, allow_nan=False).encode()


def pack_npz(arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def pack_tar(members, extra=()):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.USTAR_FORMAT) as archive:
        for name, raw in list(members.items())+list(extra):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    raw = buffer.getvalue()
    return raw, dict(a.proof(raw), members=[dict(path=n, **a.proof(b)) for n, b in members.items()])


def frame(step):
    result = {c: np.full((224, 224, 3), step % 251, np.uint8) for c in a.CAMERAS}
    result.update({n: float(step+i)/100 for i, n in enumerate(a.JOINTS)})
    return result


def history_sha(step):
    return serving.prepare_history(frame(step-1), frame(step), previous_step=step-1, current_step=step)[1]


def sign(spec):
    spec['contract_id'] = a.sha256(json.dumps({k: v for k, v in spec.items() if k != 'contract_id'},
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def fixture():
    members, roots, source_rows, receipts, recovered_npzs = {}, [], [], [], []
    counts = dict.fromkeys(a.COUNTS, 0)
    for name, seed, cut, status, end, count, partial in a.ROOTS:
        roots.append(dict(root_id=name, reset_seed=seed, cut_after_executed_control=cut,
                          physical_root_sha256='a'*64, teacher_query_seed=123))
        native = np.array([1, 2, 3], np.uint8)
        metadata = dict(schema='ab-b-so100-native-cut-v1', binding=a.SOURCE_CONTRACT,
                        step=cut, horizon=1000, query_rng=123, input_sha256=history_sha(cut),
                        native_sha256=a.array_sha(native))
        cut_arrays = dict(metadata=np.asarray(json.dumps(metadata)), mjdata=native,
            integration=np.array([cut, cut*.1], np.float64), body_pos=np.zeros((1, 3)),
            body_quat=np.array([[1., 0, 0, 0]]), pending=np.empty((0, 2), np.float32),
            joints=np.array([[frame(t)[n] for n in a.JOINTS] for t in (cut-1, cut)], np.float64))
        cut_arrays.update({c: np.stack([frame(cut-1)[c], frame(cut)[c]]) for c in a.CAMERAS})
        cut_raw = pack_npz(cut_arrays)
        source_row = dict(root_id=name, cut_after_executed_control=cut, physical_root_sha256='a'*64,
            fte_replay_status='EXACT_ARCHIVED_REPLAY', teacher_status=status, teacher_last_control=end,
            pending=None, failure=None, cut_sha256=a.proof(cut_raw)['sha256'], cut_input_sha256=history_sha(cut))
        events = [dict(kind='reset', step=0, physical_root_sha256='a'*64, initially_successful=False)]
        for step in range(1, 1001):
            control = dict(kind='control', step=step)
            if step == cut:
                control.update(observation_sha256=history_sha(cut), integration_sha256=a.array_sha(cut_arrays['integration']),
                               success=False, truncated=False)
            events.append(control)
            if step == cut:
                events.append(dict(kind='branch', arm='fte6', step=cut,
                    cut_sha256=source_row['cut_sha256'], input_sha256=source_row['cut_input_sha256']))
        events.append(dict(kind='terminal', arm='fte6', step=1000, status='TIMEOUT'))
        events.append(dict(kind='branch', arm='ddim25', step=cut,
            cut_sha256=source_row['cut_sha256'], input_sha256=source_row['cut_input_sha256']))
        query_steps = list(range(cut, end, 6))
        histories = {step: history_sha(step) for step in query_steps}
        raw = np.tile(np.array([.2, .02], np.float32), (16, 1))
        for cursor in query_steps:
            events.append(dict(kind='query', step=cursor, seed=cursor+123, raw=raw.tolist(),
                raw_sha256=a.array_sha(raw), served_sha256=a.array_sha(raw[1:7]),
                eligible_lanes=min(6, 1000-cursor), observation_sha256=histories[cursor]))
            for step in range(cursor+1, min(cursor+6, end)+1):
                success = step == end and status == 'SUCCESS'
                events.append(dict(kind='control', step=step, action=raw[1].tolist(), success=success,
                    truncated=step == 1000, dxy_m=.01 if success else .1, yaw_deg=0.,
                    observation_sha256=histories.get(step, 'b'*64), integration_sha256='c'*64))
        events.append(dict(kind='terminal', arm='ddim25', step=end, status=status))
        trace_raw = b'\n'.join(dumps(e) for e in events)
        source_row['trace_sha256'] = a.proof(trace_raw)['sha256']
        source_rows.append(source_row)
        members.update({name+'_CUT.npz': cut_raw, name+'_DIAGNOSTIC_TRACE.jsonl': trace_raw,
                        name+'_DIAGNOSTIC.json': dumps(source_row)})
        arrays = dict(cam_top=np.empty((count, 2, 224, 224, 3), np.uint8),
            cam_side=np.empty((count, 2, 224, 224, 3), np.uint8), joints=np.empty((count, 2, 5), np.float64),
            actions=np.tile(raw[1:7], (count, 1, 1)), steps=np.asarray(query_steps[:count], np.int64),
            input_sha256=np.asarray([histories[s] for s in query_steps[:count]], dtype='<U64'))
        for wi, step in enumerate(query_steps[:count]):
            for ti, t in enumerate((step-1, step)):
                obs = frame(t)
                for c in a.CAMERAS:
                    arrays[c][wi, ti] = obs[c]
                arrays['joints'][wi, ti] = [obs[n] for n in a.JOINTS]
        recovered_raw = pack_npz(arrays)
        recovered_npzs.append(recovered_raw)
        counts['controls'] += end-cut
        counts['physics_steps'] += (end-cut)*50
        counts['resets'] += 1
        counts['restores'] += 1
        receipts.append(dict(root_id=name, reset_seed=seed, status='EXACT_ORIGINAL_ACTION_REPLAY',
            original_teacher_status=status, original_teacher_last_control=end, cut_after_executed_control=cut,
            source_cut=a.proof(cut_raw), source_trace=a.proof(trace_raw), cut_input_sha256=history_sha(cut),
            cut_native_sha256=metadata['native_sha256'], cut_integration_sha256=a.array_sha(cut_arrays['integration']),
            physical_root_sha256='a'*64, verified_controls=end-cut, physics_steps=(end-cut)*50,
            queries=count+1, full_windows=count, partial_terminal_queries=1, partial_terminal_controls=partial,
            first_query_prefix_controls_checked=6, artifact=dict(path=name+'_RECOVERED.npz', **a.proof(recovered_raw)),
            shapes={k: list(v.shape) for k, v in arrays.items()}, counts_after=counts.copy(),
            returned_counts_after=counts.copy(), attempted_counts_after=counts.copy(), pending=None,
            new_teacher_queries=0, new_model_calls=0, optimizer_updates=0))
        del arrays
    source_compact = dict(contract_id=a.SOURCE_CONTRACT, shard=1, episodes=source_rows, counts=dict(controls=999), pending=None)
    source_terminal = dict(source_compact, diagnostic_type='student_state_correction', planned_root_ids=[x[0] for x in a.ROOTS],
        started_uncommitted_roots=[], not_run_roots=[], failure=None, automatic_replay=False)
    members.update({'SHARD_RESULT.json': dumps(source_compact), 'TERMINAL.json': dumps(source_terminal),
        'LEDGER.json': dumps(dict(contract_id=a.SOURCE_CONTRACT, counts=source_compact['counts'], pending=None))})
    source_raw, manifest = pack_tar(members)
    spec = dict(recovery_source=dict(contract_id=a.SOURCE_CONTRACT, archive=manifest,
        compute=dict(kernel_id=144438237, version=1)), roots=roots, limits=a.COUNTS,
        action_bounds_m=[[.075, -.17], [.39, .17]],
        environment=dict(mujoco_library_sha256='d'*64, render_vendor='Mesa'))
    sign(spec)
    return source_raw, spec, members, receipts, recovered_npzs


def recovery(spec, receipts, npzs):
    receipts = copy.deepcopy(receipts)
    members = {}
    for receipt, raw in zip(receipts, npzs):
        name = receipt['root_id']
        receipt['artifact'] = dict(path=name+'_RECOVERED.npz', **a.proof(raw))
        members[name+'_RECOVERED.npz'] = raw
        members[name+'_RECOVERY.json'] = dumps(receipt)
    ledger = dict(contract_id=spec['contract_id'], counts=a.COUNTS, returned_counts=a.COUNTS, attempted_counts=a.COUNTS,
        pending=None, committed_root_ids=[x[0] for x in a.ROOTS], committed_controls=2140)
    native = dict(contract_id=spec['contract_id'], model_instances=0, teacher_queries=0, policy_queries=0,
        optimizer_updates=0, numpy_version='2.2.6', mujoco_library=dict(bytes=123, sha256='d'*64), renderer=dict(vendor='Mesa test'))
    worker = dict(schema='ab-b-action-only-recovered-observations-v1', contract_id=spec['contract_id'], status='COMPLETE',
        failure=None, pending=None, episodes=[], samples=[], original_source=spec['recovery_source'], automatic_replay=False,
        training_qualified=False, new_policy_outcome_claim=False, model_calls=0, optimizer_updates=0,
        full_windows=354, original_queries=358, partial_terminal_queries=4, roots=receipts,
        **{k: ledger[k] for k in ('counts', 'returned_counts', 'attempted_counts', 'committed_root_ids', 'committed_controls')})
    result = dict(contract_id=spec['contract_id'], status='COMPLETE', failure=None, pending=None, automatic_replay=False,
        diagnostic_type='historical_teacher_observation_recovery', source_compute=spec['recovery_source']['compute'],
        episodes=[], samples=[], teacher_queries=0, policy_queries=0, optimizer_updates=0, training_data_admitted=False,
        new_policy_outcomes=False, worker=worker, ledger=ledger, native_runtime=native,
        counts=a.COUNTS, returned_counts=a.COUNTS, attempted_counts=a.COUNTS)
    members.update({'LEDGER.json': dumps(ledger), 'RECOVERY_RESULT.json': dumps(worker),
                    'NATIVE_RUNTIME.json': dumps(native), 'TERMINAL.json': dumps(result)})
    raw, manifest = pack_tar(members)
    result['archive'] = manifest
    return raw, result, members


class ArrayAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_raw, cls.spec, cls.source_members, cls.receipts, cls.npzs = fixture()
        cls.raw, cls.result, cls.members = recovery(cls.spec, cls.receipts, cls.npzs)

    def setUp(self):
        self.patches = [patch.object(a, 'SOURCE_BYTES', len(self.source_raw)),
                        patch.object(a, 'SOURCE_SHA', a.proof(self.source_raw)['sha256'])]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def audit(self, *, source=None, raw=None, result=None, spec=None):
        return a.audit(self.source_raw if source is None else source, self.raw if raw is None else raw,
            self.result if result is None else result, self.spec if spec is None else spec, serving.prepare_history)

    def test_all_354_windows_and_four_first_cuts_match_independently(self):
        result = self.audit()
        self.assertEqual(result['status'], 'ARRAYS_MATCH_ORIGINAL_INPUT_AND_ACTION_PROOFS')
        self.assertEqual(result['history_proofs_checked'], 354)
        self.assertEqual([r['full_windows'] for r in result['roots']], [49, 99, 129, 77])
        self.assertEqual([r['terminal_partial']['controls'] for r in result['roots']], [3, 4, 5, 4])
        self.assertEqual(result['roots'][-1]['original_teacher_status'], 'TIMEOUT')
        self.assertTrue(all(len(r['arrays']) == 6 and r['first_cut_arrays_equal'] for r in result['roots']))
        self.assertFalse(result['training_data_admitted'])
        self.assertLess(len(dumps(result)), 20*1024)

    def test_rehashed_camera_joint_action_clock_and_input_tampering_rejected(self):
        cases = [('cam_top', (1, 0, 0, 0, 0), 99), ('joints', (1, 0, 0), 999.),
                 ('actions', (1, 0, 0), np.float32(.21)), ('steps', (1,), 999),
                 ('input_sha256', (1,), '0'*64), ('cam_side', (0, 1, 0, 0, 0), 99)]
        for field, index, value in cases:
            with np.load(io.BytesIO(self.npzs[0]), allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            arrays[field][index] = value
            npzs = [pack_npz(arrays), *self.npzs[1:]]
            del arrays
            raw, result, _ = recovery(self.spec, self.receipts, npzs)
            with self.subTest(field=field), self.assertRaises(a.InvalidAudit):
                self.audit(raw=raw, result=result)

    def test_manifest_hash_duplicate_and_extra_path_rejected(self):
        with self.assertRaisesRegex(a.InvalidAudit, 'full-byte'):
            self.audit(raw=self.raw+b'x')
        for extra in ([('LEDGER.json', self.members['LEDGER.json'])], [('../escape', b'x')]):
            raw, manifest = pack_tar(self.members, extra)
            result = dict(self.result, archive=manifest)
            with self.subTest(name=extra[0][0]), self.assertRaises(a.InvalidAudit):
                self.audit(raw=raw, result=result)
        result = copy.deepcopy(self.result)
        result['archive']['members'][0]['sha256'] = '0'*64
        with self.assertRaisesRegex(a.InvalidAudit, 'member hash'):
            self.audit(result=result)

    def test_wrong_dtype_extra_array_and_partial_padding_rejected(self):
        for mode in ('dtype', 'extra', 'padding'):
            with np.load(io.BytesIO(self.npzs[0]), allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            if mode == 'dtype':
                arrays['joints'] = arrays['joints'].astype(np.float32)
            elif mode == 'extra':
                arrays['privileged_goal'] = np.zeros(2)
            else:
                arrays['actions'] = np.concatenate([arrays['actions'], arrays['actions'][:1]])
            raw, result, _ = recovery(self.spec, self.receipts, [pack_npz(arrays), *self.npzs[1:]])
            del arrays
            with self.subTest(mode=mode), self.assertRaises(a.InvalidAudit):
                self.audit(raw=raw, result=result)

    def test_header_capacity_and_unsafe_npz_refused_before_allocation(self):
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, dict(descr='<f8', fortran_order=False, shape=(10**12,)))
        for filename in ('joints.npy', '../joints.npy'):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(filename, header.getvalue())
            with patch.object(a.np, 'empty', side_effect=AssertionError('unexpected array allocation')):
                with self.subTest(filename=filename), self.assertRaises(a.InvalidAudit):
                    a.load_npz(buffer.getvalue(), {'joints': (None, np.float64)}, cap=1024)
        payload = io.BytesIO()
        np.save(payload, np.zeros(1))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            archive.writestr('joints.npy', payload.getvalue())
            archive.writestr('joints.npy', payload.getvalue())
        with self.assertRaises(a.InvalidAudit):
            a.load_npz(buffer.getvalue(), {'joints': ((1,), np.float64)}, cap=1024)

    def test_original_native_payload_and_header_accept_actual_size_but_bound_expansion(self):
        with np.load(io.BytesIO(self.source_members['b02ag-r02_CUT.npz']), allow_pickle=False) as source:
            packet = {name: source[name] for name in source.files}
        # Measured original mjdata.npy is 17,485,000 bytes: 128 header +
        # 17,484,872 native bytes. No physical state or real archive is used.
        packet['mjdata'] = np.zeros(17_484_872, dtype=np.uint8)
        raw = pack_npz(packet)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            self.assertEqual(len(archive.infolist()), 9)
            self.assertEqual(archive.getinfo('mjdata.npy').file_size, 17_485_000)
            self.assertGreater(sum(i.file_size for i in archive.infolist()), 8*a.MIB)
            self.assertLess(sum(i.file_size for i in archive.infolist()), a.CUT_ARRAY_CAP)
            with archive.open('mjdata.npy') as stream:
                self.assertEqual(np.lib.format.read_magic(stream), (1, 0))
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                self.assertEqual((shape, fortran, dtype, stream.tell()), ((17_484_872,), False, np.dtype('uint8'), 128))
        restored = a.load_cut_npz(raw)
        self.assertEqual(restored['mjdata'].nbytes, 17_484_872)
        self.assertEqual(a.array_sha(restored['mjdata']), a.array_sha(packet['mjdata']))
        del restored
        # Even a native member just under 24MiB must fail if the nine members'
        # total expansion exceeds 24MiB. Rejection precedes NumPy allocation.
        packet['mjdata'] = np.zeros(a.CUT_ARRAY_CAP-128, dtype=np.uint8)
        total_overflow = pack_npz(packet)
        packet['mjdata'] = np.zeros(a.CUT_ARRAY_CAP+1, dtype=np.uint8)
        member_overflow = pack_npz(packet)
        del packet
        for candidate in (total_overflow, member_overflow):
            with self.subTest(bytes=len(candidate)), patch.object(a.np, 'empty', side_effect=AssertionError('must reject before allocation')):
                with self.assertRaisesRegex(a.InvalidAudit, 'expansion'):
                    a.load_cut_npz(candidate)
        with self.assertRaisesRegex(a.InvalidAudit, 'compressed capacity'):
            a.load_cut_npz(b'0'*(a.CUT_COMPRESSED_CAP+1))

    def test_incomplete_and_unmatched_compact_result_refused(self):
        for field, value in [('status', 'INCOMPLETE'), ('training_data_admitted', True), ('counts', {})]:
            result = dict(self.result, **{field: value})
            with self.subTest(field=field), self.assertRaises(a.InvalidAudit):
                self.audit(result=result)
        spec = copy.deepcopy(self.spec)
        spec['limits']['controls'] = 2141
        with self.assertRaisesRegex(a.InvalidAudit, 'contract digest'):
            self.audit(spec=spec)

    def test_corrupt_source_terminal_partial_cannot_be_relabelled_complete(self):
        members = self.source_members.copy()
        name = a.ROOTS[0][0]
        events = [json.loads(line) for line in members[name+'_DIAGNOSTIC_TRACE.jsonl'].splitlines()]
        del events[-2]  # Drop the real terminal control, retaining the claimed terminal.
        members[name+'_DIAGNOSTIC_TRACE.jsonl'] = b'\n'.join(dumps(e) for e in events)
        row = json.loads(members[name+'_DIAGNOSTIC.json'])
        row['trace_sha256'] = a.proof(members[name+'_DIAGNOSTIC_TRACE.jsonl'])['sha256']
        members[name+'_DIAGNOSTIC.json'] = dumps(row)
        for filename in ('SHARD_RESULT.json', 'TERMINAL.json'):
            value = json.loads(members[filename])
            value['episodes'][0] = row
            members[filename] = dumps(value)
        source_raw, source_manifest = pack_tar(members)
        spec = copy.deepcopy(self.spec)
        spec['recovery_source']['archive'] = source_manifest
        sign(spec)
        receipts = copy.deepcopy(self.receipts)
        receipts[0]['source_trace'] = a.proof(members[name+'_DIAGNOSTIC_TRACE.jsonl'])
        raw, result, _ = recovery(spec, receipts, self.npzs)
        with patch.object(a, 'SOURCE_BYTES', len(source_raw)), patch.object(a, 'SOURCE_SHA', a.proof(source_raw)['sha256']):
            with self.assertRaisesRegex(a.InvalidAudit, 'partial/nonterminal'):
                self.audit(source=source_raw, raw=raw, result=result, spec=spec)


if __name__ == '__main__':
    unittest.main(verbosity=2)
