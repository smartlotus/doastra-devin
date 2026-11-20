"""A transfer receipt must bind both the original science and full Drive bytes."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / 'research/ab_a_next'))
import collect_native003_kaggle_archive as collector


class KaggleNativeReceiptTests(unittest.TestCase):
    def test_real_compute_result_requires_the_bound_archive_and_execution_audit(self):
        result = json.loads((TASK / 'reports/ab_a_next/native_gpu_003/NATIVE_QUALIFICATION_RESULT.json').read_bytes())
        archive = json.loads((TASK / 'reports/ab_a_next/native_gpu_003/READBACK.json').read_bytes())['archive']
        spec = json.loads((TASK / 'plans/20261112_ab_a_next/native_qualification_003/SPEC.json').read_bytes())
        expected = dict(run_id=spec['run_id'], folder_id='reserved-folder', archive=archive,
                        compute=dict(kernel_id=144899964, version=1), compact_results=[], expected_spec=spec)
        binding = dict(reserved_drive_id='reserved-file')
        receipt = dict({key: value for key, value in expected.items() if key != 'expected_spec'},
                       schema='cloud-direct-write-v1', status='FULL_BYTE_SHA256_PASS', scientific_calls=0,
                       automatic_replay=False,
                       uploaded=dict({key: archive[key] for key in ('name', 'bytes', 'sha256')},
                                     file_id='reserved-file', provider_readback='FULL_BYTE_SHA256_PASS'),
                       native_archive_audit=dict(status='NATIVE_ARCHIVE_EXECUTION_RECOMPUTED_PASS',
                           counts=result['cumulative_counts'], compared_units=24, OS_verified_workers=40,
                           complete_checkpoints=16, verified_members=len(archive['files'])))
        collector.validate_receipt(receipt, expected, binding, result)
        for path, value in [(('uploaded', 'file_id'), 'another-file'),
                            (('uploaded', 'sha256'), '0' * 64),
                            (('uploaded', 'provider_readback'), 'METADATA_ONLY'),
                            (('compute', 'version'), 2),
                            (('native_archive_audit', 'complete_checkpoints'), 15),
                            (('native_archive_audit', 'counts', 'controls'), 287),
                            (('automatic_replay',), True)]:
            bad = copy.deepcopy(receipt)
            target = bad
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                collector.validate_receipt(bad, expected, binding, result)
        with patch.object(collector.native, 'validate_result', return_value=False), self.assertRaises(ValueError):
            collector.validate_receipt(receipt, expected, binding, result)


if __name__ == '__main__':
    unittest.main()
