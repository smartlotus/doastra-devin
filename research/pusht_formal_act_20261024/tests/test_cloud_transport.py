from pathlib import Path
import tempfile
import unittest
from research.pusht_formal_act_20261024 import small_bundle
from research.pusht_formal_act_20261024.cloud_job import counts
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read


class TransportTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]/'.runtime/formal_act_20261024_tests'
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root); self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def test_original_metadata_return_excludes_tensor_and_credentials(self):
        source = self.base/'source'; source.mkdir()
        for name in ('FINAL.json', 'JOB_EXIT.json', 'runs/24_7101/STATUS.json'):
            atomic(source/name, dict(status='FIXTURE_ONLY'))
        atomic(source/'private/access.json', {'fixture_secret':'DO_NOT_RETURN'})
        (source/'tensor.pt').write_bytes(b'NOT_A_REAL_MODEL')
        context = dict(endpoint='fixture', task_id='fixture')
        small_bundle.prepare(source, self.base/'parts', context)
        result = small_bundle.materialize(self.base/'parts', self.base/'restored', context)
        self.assertEqual(set(result['files']), {'FINAL.json','JOB_EXIT.json','runs/24_7101/STATUS.json'})
        for name in result['files']: self.assertEqual((source/name).read_bytes(), (self.base/'restored'/name).read_bytes())
        self.assertFalse(small_bundle.allowed('../private/access.json'))

    def test_tampered_transport_cannot_return_evidence(self):
        source = self.base/'source'; source.mkdir()
        for name in ('FINAL.json', 'JOB_EXIT.json'): atomic(source/name, {})
        small_bundle.prepare(source, self.base/'parts', {})
        (self.base/'parts/return_0000.bin').write_bytes(b'corrupt')
        with self.assertRaises(ValueError): small_bundle.materialize(self.base/'parts', self.base/'bad', {})
        self.assertFalse((self.base/'bad').exists())

    def test_crashed_worker_does_not_claim_known_physical_count(self):
        atomic(self.base/'runs/24_7101/STATUS.json', dict(event='WORK_COMMITTED', step=17))
        atomic(self.base/'children/24_7101_train/EXIT.json', dict(exit_code=-9))
        value = counts(self.base)
        self.assertEqual(value['proven_formal_updates'], 17)
        self.assertTrue(value['uncommitted_compute_unknown'])
        atomic(self.base/'runs/24_7101/STATUS.json', dict(event='PAUSED', step=17), replace=True)
        atomic(self.base/'children/24_7101_train/EXIT.json', dict(exit_code=0), replace=True)
        self.assertFalse(counts(self.base)['uncommitted_compute_unknown'])

    def test_actual_source_packet_roundtrip_uses_existing_reassembler(self):
        from research.pusht_formal_act_20261024.packet import build
        from research.pusht_dataset192_export_fix_20261023.bootstrap_packet import materialize
        from research.pusht_formal_act_20261024.portable_unit.manifest import sha
        project = Path(__file__).resolve().parents[3]
        result = build(self.base/'package')
        source = project/result['source_packet_path']
        small_bundle.prepare_source(source, self.base/'upload')
        receipt = materialize(self.base/'upload')
        self.assertEqual(receipt['sha256'], result['source_packet_sha256'])
        self.assertEqual(sha(self.base/'upload/SOURCE_PACKET.tar'), sha(source))
        with self.assertRaises(FileExistsError): materialize(self.base/'upload')


if __name__ == '__main__': unittest.main()
