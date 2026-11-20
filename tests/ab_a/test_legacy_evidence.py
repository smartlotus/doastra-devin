import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'research/ab_a'))
import a02_legacy_evidence as worker
import freeze_a02_legacy_evidence as freezer
import operate_a02_legacy_evidence as operator


class LegacyEvidenceTests(unittest.TestCase):
    def fixture(self, root):
        inputs = root / 'input'
        inputs.mkdir()
        rows = []
        checkpoint = dict(next_control=16, controls_before_stop=16, automatic_replay=False)
        for suffix in range(8, 12):
            run_id = f'ab_a_a02_native_qualification_20261110_{suffix:03d}'
            mount = inputs / str(suffix)
            folder = mount / run_id
            folder.mkdir(parents=True)
            (folder / 'CHECKPOINT.json').write_text(json.dumps(checkpoint))
            (folder / 'checkpoint.pkl').write_bytes(b'opaque pickle never deserialize')
            (folder / 'trace.npz').write_bytes(b'original trace')
            (mount / 'native_inputs').mkdir()
            (mount / 'native_inputs' / 'unrelated').write_bytes(b'not included')
            (mount / 'NATIVE_PHASE1_STDOUT.txt').write_bytes(b'')
            rows.append(dict(run_id=run_id, kernel_source=f'lotus30/run-{suffix}/1',
                             checkpoint=checkpoint.copy(), audit={'run_id': run_id}))
        heads = inputs / 'heads'
        heads.mkdir()
        pins = {}
        for index in range(7):
            path = heads / f'head{index}.bin'
            path.write_bytes(bytes([index]))
            pins[path.name] = worker.proof(path)
        manifest = heads / 'AB_A_FTE_MANIFEST.json'
        manifest.write_text(json.dumps({'files': pins}))
        spec = dict(run_id=operator.RUN_ID, legacy_runs=rows, heads_manifest=worker.proof(manifest),
                    head_pins=pins, durable_native_reference={'file_id': 'durable-original'},
                    native_packet={'source': 'fixture', 'disposition': 'RECONSTRUCTIBLE_PINNED_INPUTS'},
                    binding='a' * 64, modules={}, active_seconds=300)
        return spec, inputs

    def test_pack_copies_opaque_checkpoint_traces_heads_and_missing_log_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec, inputs = self.fixture(root)
            evidence = root / 'evidence'
            with patch('pickle.loads', side_effect=AssertionError('must never deserialize')), \
                    patch('pickle.load', side_effect=AssertionError('must never deserialize')):
                result = worker.pack(spec, inputs, evidence)
            result['active_seconds'] = 0.1
            operator.validate_storage_result(result, spec)
            self.assertEqual(len(list((evidence / 'heads').iterdir())), 8)
            self.assertEqual(len(list(evidence.rglob('checkpoint.pkl'))), 4)
            self.assertFalse(list(evidence.rglob('unrelated')))
            self.assertEqual(result['legacy_runs'][0]['phase1_logs_missing'],
                             ['NATIVE_PHASE1_STDERR.txt', 'NATIVE_PHASE1_RETURN.json'])
            for key in ('native_controls', 'model_queries', 'optimizer_updates', 'scientific_calls'):
                self.assertEqual(result[key], 0)
            with self.assertRaises(FileExistsError):
                worker.pack(spec, inputs, evidence)

    def test_wrong_checkpoint_duplicate_mount_or_head_corruption_is_rejected(self):
        for corruption in ('checkpoint', 'duplicate', 'head'):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                spec, inputs = self.fixture(root)
                if corruption == 'checkpoint':
                    path = next(inputs.rglob('CHECKPOINT.json'))
                    path.write_text(json.dumps(dict(next_control=17, controls_before_stop=16)))
                elif corruption == 'duplicate':
                    (inputs / 'duplicate' / spec['legacy_runs'][0]['run_id']).mkdir(parents=True)
                else:
                    next(inputs.rglob('head0.bin')).write_bytes(b'corrupted')
                with self.assertRaises(ValueError):
                    worker.pack(spec, inputs, root / 'evidence')

    def test_cloud_archive_result_and_manifest_are_bound_without_scientific_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec, inputs = self.fixture(root)
            working = root / 'working'
            working.mkdir()
            with patch.object(worker.signal, 'signal'), patch.object(worker.signal, 'alarm', create=True), \
                    patch.object(worker.signal, 'SIGALRM', 14, create=True):
                result = worker.cloud_job(spec, root, inputs, working)
            receipt = json.loads((working / worker.RECEIPT).read_bytes())
            operator.validate_storage_result(result, spec)
            operator.validate_archive(receipt['archive'])
            archive_path = working / receipt['archive']['name']
            self.assertEqual(worker.digest(archive_path), receipt['archive']['sha256'])
            self.assertEqual(receipt['status'], 'EVIDENCE_ARCHIVED_AWAITING_DRIVE')
            self.assertIs(result['a03_open'], False)
            bad = copy.deepcopy(result)
            bad['model_queries'] = 1
            with self.assertRaises(ValueError):
                operator.validate_storage_result(bad, spec)

    def test_freezer_reads_existing_audits_without_mutating_run_state(self):
        spec = freezer.input_spec()
        self.assertEqual(len(spec['legacy_runs']), 4)
        self.assertEqual(sum(row['checkpoint']['controls_before_stop'] for row in spec['legacy_runs']), 64)
        self.assertEqual(spec['heads_manifest'], freezer.HEAD_MANIFEST)
        self.assertEqual(len(spec['head_pins']), 7)
        self.assertEqual(spec['active_seconds'], 300)


if __name__ == '__main__':
    unittest.main()
