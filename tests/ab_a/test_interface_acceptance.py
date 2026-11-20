import copy
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'research/ab_a'))
import operate_a02_interface as operator


class InterfaceAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(run_id=operator.RUN_ID, binding='b' * 64, initial_controls=67,
                         roots=[dict(reset_seed=100 + i, condition='home') for i in range(8)], modules={},
                         branch_controls=27, active_seconds=3300, limits=dict(controls=512,
                         physics_steps=25600, resets=8, renders=500, restores=17,
                         active_queries=432, shadow_queries=216, optimizer_updates=0))
        counts = dict(controls=507, physics_steps=25350, resets=8, renders=465, restores=17,
                      active_queries=432, shadow_queries=216, optimizer_updates=0)
        cases = [dict(case=i, seed=100 + i, condition='home', fte_seed=6101 if i % 2 == 0 else 6102,
                      compared_controls=27, trace_sha256='a' * 64, baseline_trace_sha256='a' * 64,
                      shadow_trace_sha256='a' * 64, cut_sha256='c' * 64, paired_equal=True,
                      external_stop_resume=i == 0, terminal=False) for i in range(8)]
        matrix = dict(status=operator.PASS, run_id=operator.RUN_ID, binding=self.spec['binding'],
                      counts=copy.deepcopy(counts), cases=cases, stop_resume=True,
                      optimizer_updates=0, a03_open=False)
        self.result = dict(status=operator.PASS, run_id=operator.RUN_ID, automatic_replay=False,
                           a03_open=False, active_seconds=100, counts=dict(run_id=operator.RUN_ID,
                           binding=self.spec['binding'], counts=counts, pending=None), matrix=matrix)

    def test_corrupt_budget_identity_pair_or_control_count_is_rejected(self):
        operator.validate_storage_result(self.result, self.spec)
        for path, value in [(('counts', 'counts', 'controls'), 513),
                            (('counts', 'counts', 'physics_steps'), 25349),
                            (('counts', 'counts', 'optimizer_updates'), 1),
                            (('counts', 'binding'), 'd' * 64),
                            (('matrix', 'cases', 0, 'seed'), 999),
                            (('matrix', 'cases', 0, 'paired_equal'), False),
                            (('matrix', 'cases', 0, 'compared_controls'), 26),
                            (('a03_open',), True)]:
            with self.subTest(path=path):
                bad = copy.deepcopy(self.result)
                node = bad
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.assertRaises(ValueError):
                    operator.validate_storage_result(bad, self.spec)

    def test_failure_without_completed_matrix_is_archivable(self):
        failed = dict(run_id=operator.RUN_ID, status='CODE_NOT_QUALIFIED',
                      automatic_replay=False, a03_open=False, failure={'stage': 'setup'})
        operator.validate_storage_result(failed, self.spec)
        with self.assertRaises(KeyError):
            operator.validate_result(failed, self.spec)

    def test_manifest_rejects_escape_duplicate_and_oversized_members(self):
        proof = dict(name=operator.RESULT, bytes=10, sha256='a' * 64)
        archive = dict(name=f'doastra_{operator.RUN_ID}_{"b" * 16}.tar.gz',
                       bytes=100, sha256='b' * 64, files=[proof])
        operator.validate_archive(archive)
        for name in ('../outside', '/absolute', 'C:/drive', 'x\\escape', 'x//y', 'x/./y'):
            with self.subTest(name=name):
                bad = copy.deepcopy(archive)
                bad['files'].append(dict(proof, name=name))
                with self.assertRaises(ValueError):
                    operator.validate_archive(bad)
        for members in ([proof, proof], [dict(proof, bytes=operator.MAX_BYTES + 1)]):
            with self.assertRaises(ValueError):
                operator.validate_archive(dict(archive, files=members))

    def test_failure_binding_accepts_durable_result_and_preserves_failure(self):
        failed = dict(run_id=operator.RUN_ID, status='CODE_NOT_QUALIFIED',
                      automatic_replay=False, a03_open=False)
        raw = json.dumps(failed).encode()
        compact = dict(name=operator.RESULT, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        archive = dict(name=f'doastra_{operator.RUN_ID}_{"a" * 16}.tar.gz', bytes=100,
                       sha256='a' * 64, files=[compact])
        compute = dict(provider_status='COMPLETE', run_id=operator.RUN_ID, ref=operator.REF,
                       version=1, kernel_id=123, automatic_replay=False, source_sha256='e' * 64,
                       archive={key: archive[key] for key in ('name', 'bytes', 'sha256')})
        cloud = dict(run_id=operator.RUN_ID, status='A02_INTERFACE_ARCHIVED_AWAITING_DRIVE',
                     automatic_replay=False, modules={}, result_status=failed['status'], archive=archive)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, value in [('READBACK.json', compute), (operator.RECEIPT, cloud),
                                ('SAVE_RESPONSE.json', {'kernelId': 123})]:
                (folder / name).write_text(json.dumps(value))
            (folder / operator.RESULT).write_bytes(raw)
            with patch.object(operator, 'FOLDER', folder), patch.object(operator, 'freeze', return_value={'spec': self.spec}):
                bound = operator.binding()
                uploaded = dict(bound['compute']['archive'], file_id='same-object-id', provider_readback='FULL_BYTE_SHA256_PASS')
                receipt = dict(schema='cloud-direct-write-v1', run_id=operator.RUN_ID,
                    folder_id=operator.DESTINATION, status='FULL_BYTE_SHA256_PASS', automatic_replay=False,
                    scientific_calls=0, compute=compute, archive=archive, compact_results=[compact],
                    uploaded=uploaded, intended_file_id=uploaded['file_id'])
                metadata = dict(id=uploaded['file_id'], name=archive['name'], size=str(archive['bytes']),
                                sha256Checksum=archive['sha256'], parents=[operator.DESTINATION], trashed=False)
                class Response:
                    def json(self):
                        return metadata
                class Drive:
                    def request(self, *args, **kwargs):
                        return nullcontext(Response())
                bodies = {'AB_A_DRIVE_RECEIPT.json': json.dumps(receipt).encode(), operator.RESULT: raw}
                with patch.object(operator.publisher, 'drive_session', return_value=Drive()):
                    accepted = operator.accept(bound['spec'], bodies, {})
                    self.assertEqual(accepted['status'], 'CODE_NOT_QUALIFIED')
                    self.assertIs(accepted['a03_open'], False)
                    metadata['id'] = 'other-object-id'
                    with self.assertRaises(ValueError):
                        operator.accept(bound['spec'], bodies, {})


if __name__ == '__main__':
    unittest.main()
