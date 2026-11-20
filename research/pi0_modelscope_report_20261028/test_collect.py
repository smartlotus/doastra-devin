import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import collect as c

HERE = Path(__file__).parent
PROJECT = HERE.parents[1]


class CollectorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=HERE, prefix='fixture_')
        self.base = Path(self.tmp.name)
        self.run = self.base/'formal'; self.run.mkdir()
        contract_path = PROJECT/'plans/pi0_min_train_20261021/SCIENCE_NEXT_004.json'
        contract = json.loads(contract_path.read_text())
        self.identity = dict.fromkeys(c.IDENTITY_KEYS, 'a'*64)
        self.identity.update(scientific_contract_sha256=c.CONTRACT_SHA,
                             base_sha256=contract['model']['base_sha256'],
                             recipe_sha256=hashlib.sha256(c.encoded(contract['training'])).hexdigest())
        self.request = dict(formal_run=str(self.run), contract_path=str(contract_path),
                            contract_sha256=c.CONTRACT_SHA, identity=self.identity,
                            roots=c.ROOTS, max_input_bytes=1024**2,
                            analysis_path=str(PROJECT/'research/pi0_min_train_20261021/platform_v1/analysis.py'))
        self.unit = f'{c.ENDPOINTS[0]}/{c.ROOTS[0]}_home'

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, path, value):
        dest = self.run/path
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = value if isinstance(value, bytes) else c.encoded(value)
        dest.write_bytes(data)
        return dict(path=path, sha256=hashlib.sha256(data).hexdigest())

    def closed(self, status='VALID_FAILURE', **overrides):
        row = dict(identity=dict(self.identity, endpoint=c.ENDPOINTS[0]), root=c.ROOTS[0],
                   condition='home', status=status, success=status == 'VALID_SUCCESS',
                   pending_native_transaction=None, inference_ms=[1.0, 3.0])
        row.update(overrides)
        ref = self.put(self.unit+'/RESULT.json', row)
        self.put(self.unit+'/CLOSED.json', dict(status=status, result_sha256=ref['sha256']))
        self.put(self.unit+'/EVENTS.jsonl', b'{"fixture_only":true}\n')
        return row

    def test_absent_full24_no_zero_rate(self):
        result = c.collect(self.request, scientific=True)
        self.assertEqual(result['counts']['NOT_RUN'], 24)
        self.assertEqual(len(result['episodes']), 24)
        self.assertEqual(result['original_scientific_analysis']['status'], 'NOT_RUN_NO_OBSERVED_EPISODES')
        self.assertNotIn('success_rate', result)
        for row in result['episodes']:
            for field in ('observed_inference_seed', 'recorded_wall_duration_seconds', 'termination_reason', 'controls_completed', 'physics_completed', 'initial_fingerprint'):
                self.assertIsNone(row[field])
            self.assertEqual(row['registered_inference_seed'], row['root']+1000000+7101)
        self.assertIsNone(result['episodes'][12]['endpoint_weight_sha256'])
        payloads = c.render(result)
        self.assertEqual(len(payloads['episodes.csv'].splitlines()), 25)
        self.assertLess(sum(map(len, payloads.values())), c.OUTPUT_CAP)

    def test_closed_exact_identity_and_trace(self):
        self.closed('VALID_SUCCESS')
        result = c.collect(self.request)
        self.assertEqual(result['counts']['VALID_SUCCESS'], 1)
        row = result['episodes'][0]
        self.assertEqual(row['inference_ms_mean'], 2)
        self.assertEqual(row['trace_ref']['bytes'], 22)
        self.assertEqual(row['identity'], dict(self.identity, endpoint=c.ENDPOINTS[0]))
        self.assertIsNone(row['recorded_wall_duration_seconds'])

    def test_recorded_episode_fields_and_timestamps(self):
        seed = c.ROOTS[0]+1000000+7101
        self.closed('VALID_SUCCESS', inference_seed=seed, reason='FIRST_HIT',
                    controls_completed=12, physics_completed=600, initial_fingerprint='b'*64)
        ref = hashlib.sha256((self.run/self.unit/'RESULT.json').read_bytes()).hexdigest()
        self.put(self.unit+'/CLOSED.json', dict(status='VALID_SUCCESS', result_sha256=ref, epoch=1012.5))
        self.put(self.unit+'/OPENED.json', dict(identity=dict(self.identity, endpoint=c.ENDPOINTS[0]), epoch=1000))
        result = c.collect(self.request)
        row = result['episodes'][0]
        self.assertEqual(row['recorded_wall_duration_seconds'], 12.5)
        self.assertEqual(row['registered_inference_seed'], seed)
        self.assertEqual(row['observed_inference_seed'], seed)
        self.assertEqual(row['endpoint_weight_sha256'], self.identity['base_sha256'])
        self.assertEqual(row['termination_reason'], 'FIRST_HIT')
        self.assertEqual(row['controls_completed'], 12)
        self.assertEqual(row['physics_completed'], 600)
        self.assertEqual(row['initial_fingerprint'], 'b'*64)
        self.assertTrue(row['opened_ref']['sha256'])
        csv_row = next(csv.DictReader(io.StringIO(c.render(result)['episodes.csv'].decode())))
        self.assertEqual(csv_row['recorded_wall_duration_seconds'], '12.5')
        self.assertEqual(csv_row['termination_reason'], 'FIRST_HIT')
        self.assertEqual(csv_row['opened_sha256'], row['opened_ref']['sha256'])
        self.assertIsNone(result['episodes'][12]['endpoint_weight_sha256'])

    def test_opened_identity_duration_and_seed_rejection(self):
        self.closed()
        ref = hashlib.sha256((self.run/self.unit/'RESULT.json').read_bytes()).hexdigest()
        self.put(self.unit+'/CLOSED.json', dict(status='VALID_FAILURE', result_sha256=ref, epoch=999))
        for obj, message in ((dict(identity={}, epoch=1000), 'OPENED identity'),
                             (dict(identity=dict(self.identity, endpoint=c.ENDPOINTS[0]), epoch=1000), 'Negative recorded')):
            self.put(self.unit+'/OPENED.json', obj)
            with self.assertRaisesRegex(ValueError, message):
                c.collect(self.request)
        self.put(self.unit+'/OPENED.json', b'{"epoch":NaN}')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            c.collect(self.request)
        self.closed(inference_seed=1)
        with self.assertRaisesRegex(ValueError, 'seed differs'):
            c.collect(self.request)

    def test_hash_and_identity_rejections(self):
        self.closed()
        (self.run/self.unit/'RESULT.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'CLOSED/result'):
            c.collect(self.request)
        self.closed(root=99)
        with self.assertRaisesRegex(ValueError, 'root/condition'):
            c.collect(self.request)
        self.closed(identity={})
        with self.assertRaisesRegex(ValueError, 'identity'):
            c.collect(self.request)

    def test_markers_do_not_prove_running(self):
        self.put(self.unit+'/OPENED.json', dict(identity=self.identity, epoch=1))
        result = c.collect(self.request, scientific=True)
        self.assertIsNone(result['episodes'][0]['status'])
        self.assertEqual(result['counts']['EVIDENCE_INCOMPLETE'], 1)
        self.assertEqual(result['original_scientific_analysis']['status'], 'WITHHELD_INCOMPLETE_LOCAL_EVIDENCE')

    def test_authoritative_observation_freshness(self):
        self.put(self.unit+'/OPENED.json', {})
        obj = dict(schema='pi0.controller.process_observation.v1', identity=dict(self.identity, endpoint=c.ENDPOINTS[0]),
                   unit_directory=self.unit, observed_epoch=1000, state='RUNNING', process_alive=True,
                   authority=dict(kind='PROVIDER_PROCESS_OBSERVATION', instance_id='fixture', process_id=123,
                                  process_start_id='creation-time', source_ref=self.put('observations/provider.json', {'fixture': True})))
        ref = self.put('observations/process.json', obj)
        self.request['observations'] = {self.unit: ref}
        self.assertEqual(c.collect(self.request, now=1010)['counts']['RUNNING'], 1)
        with self.assertRaisesRegex(ValueError, 'stale'):
            c.collect(self.request, now=1121)
        obj.update(state='TERMINAL_INCOMPLETE', process_alive=False)
        self.request['observations'][self.unit] = self.put('observations/terminal.json', obj)
        self.assertEqual(c.collect(self.request, now=1010)['counts']['UNKNOWN'], 1)

    def test_native_unknown_and_invalid_kept(self):
        self.closed('UNKNOWN', pending_native_transaction={'unknown': True})
        self.assertEqual(c.collect(self.request)['counts']['UNKNOWN'], 1)
        self.closed('INVALID', success=False)
        result = c.collect(self.request)
        self.assertEqual(result['counts']['INVALID'], 1)
        self.assertEqual(result['task_valid_n'], 0)

    def test_valid_semantics_and_qualification_rejected(self):
        for kwargs in ({'success': True}, {'pending_native_transaction': {}}, {'qualification': True}):
            self.closed(**kwargs)
            with self.assertRaises(ValueError):
                c.collect(self.request)

    def test_contract_roots_and_budget(self):
        self.request['roots'] = list(range(6))
        with self.assertRaisesRegex(ValueError, 'six roots'):
            c.collect(self.request)
        self.request['roots'] = c.ROOTS
        self.closed()
        self.request['max_input_bytes'] = 1
        with self.assertRaisesRegex(ValueError, 'budget'):
            c.collect(self.request)

    def test_training_receipt_offline_binding(self):
        cp = self.put('checkpoints/step250.pt', b'fixture-not-a-real-checkpoint')
        receipt = dict(identity=self.identity, execution_kind='REAL_PI0_COMMON96', status='COMMITTED',
                       object='step250.pt', step=250, bytes=len(b'fixture-not-a-real-checkpoint'), sha256=cp['sha256'],
                       provider=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK', sha256=cp['sha256'], bytes=len(b'fixture-not-a-real-checkpoint')))
        rp = self.put('checkpoints/step250.COMMITTED.json', receipt)
        tr = self.put('training/RESULT.json', dict(identity=self.identity, execution_kind='REAL_PI0_COMMON96',
                     status='TRAINING250_DURABLE', step=250, lineage_optimizer_updates=250,
                     checkpoint_receipt='/old-vm/checkpoints/step250.COMMITTED.json'))
        self.request['training'] = dict(result=tr, checkpoint_receipt=rp, checkpoint=cp)
        result = c.collect(self.request)
        self.assertTrue(result['training']['complete250_receipt_verified'])
        self.assertEqual(result['episodes'][12]['endpoint_weight_sha256'], cp['sha256'])
        self.assertIn('NOT_LOAD_PROOF', result['episodes'][12]['weight_identity_basis'])
        self.assertEqual(result['paper_eligibility'], 'NOT_ESTABLISHED_BY_COLLECTOR')
        (self.run/cp['path']).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            c.collect(self.request)

    def test_output_exclusive_and_floor(self):
        result = c.collect(self.request)
        dest = self.base/'report'
        with patch.object(c.shutil, 'disk_usage') as disk:
            disk.return_value.free = c.FLOOR
            with self.assertRaisesRegex(ValueError, 'disk floor'):
                c.write_report(dest, result)
        c.write_report(dest, result)
        with self.assertRaisesRegex(ValueError, 'New output'):
            c.write_report(dest, result)

    def test_training_failure_without_checkpoint(self):
        tr = self.put('training/FAILED.json', dict(identity=self.identity, execution_kind='REAL_PI0_COMMON96',
                      status='UNKNOWN_IN_FLIGHT_NO_AUTOMATIC_REPLAY', step=7,
                      phase='OPTIMIZER_IN_FLIGHT', error_type='RuntimeError'))
        self.request['training'] = dict(result=tr, checkpoint_receipt=None, checkpoint=None)
        training = c.collect(self.request)['training']
        self.assertEqual(training['status'], 'UNKNOWN_IN_FLIGHT_NO_AUTOMATIC_REPLAY')
        self.assertEqual(training['completed_step'], 7)
        self.assertFalse(training['complete250_receipt_verified'])

    def test_paths_and_scientific_import_unavailable(self):
        for path in ('../secret', '.private/file', 'access/file', '/tmp/x', 'a\\b'):
            with self.assertRaises(ValueError):
                c.inside(self.run, path)
        self.closed()
        with patch.object(c.importlib.util, 'module_from_spec') as module:
            # Exercise actual opt-in route without importing NumPy or Torch.
            with patch('importlib.machinery.SourceFileLoader.exec_module', side_effect=ModuleNotFoundError('no numpy', name='numpy')):
                result = c.collect(self.request, scientific=True)
        self.assertEqual(result['original_scientific_analysis']['status'], 'UNAVAILABLE_NUMPY_NOT_INSTALLED')


if __name__ == '__main__':
    unittest.main(verbosity=2)
