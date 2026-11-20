"""Offline regressions for the launch003 continuation entry; no provider call."""
import tempfile
import unittest
from pathlib import Path

from research.act_continuation_20261027.recovery351.deployment003_launch import continue003 as C
from research.act_continuation_20261027.recovery351.deployment003_launch import launch as L
from research.pusht_formal_act_20261024.portable_unit.manifest import read


class Continue003Tests(unittest.TestCase):
    def test_prepare_reuses_packet_and_mints_new_grant(self):
        with tempfile.TemporaryDirectory() as directory:
            state, private = Path(directory) / 'state', Path(directory) / 'private'
            old = (L.STATE, L.PRIVATE, L.HOST_DIR, L.GRANT_DS, L.KERNEL)
            try:
                result = C.prepare(state, private)
                plan = read(state / 'PLAN.json')
                readback = read(state / 'input_publish/READBACK.json')
            finally:
                L.STATE, L.PRIVATE, L.HOST_DIR, L.GRANT_DS, L.KERNEL = old
            self.assertEqual(result['status'], 'LAUNCH003_PREPARED_NO_PROVIDER_CALL')
            self.assertEqual(plan['grant_dataset'], C.GRANT_DS)
            self.assertEqual(plan['kernel'], C.KERNEL)
            self.assertEqual(plan['inputs'][-1], C.GRANT_DS + '/1')
            self.assertEqual(plan['packet']['bytes'], 199987200)
            self.assertEqual(plan['state'], str(state.relative_to(C.ROOT)))
            self.assertEqual(readback['status'], 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED')
            self.assertTrue((private / 'grant/upload/dataset-metadata.json').is_file())

    def test_prepare_refuses_existing_state(self):
        with tempfile.TemporaryDirectory() as directory:
            state, private = Path(directory) / 'state', Path(directory) / 'private'
            state.mkdir()
            old = (L.STATE, L.PRIVATE, L.HOST_DIR, L.GRANT_DS, L.KERNEL)
            try:
                with self.assertRaises(ValueError):
                    C.prepare(state, private)
            finally:
                L.STATE, L.PRIVATE, L.HOST_DIR, L.GRANT_DS, L.KERNEL = old

    def test_quota_and_freeze_pass_explicit_state_paths(self):
        seen = {}
        old_quota, old_freeze = L.quota, L.freeze
        L.quota = lambda path=None: seen.setdefault('quota', path)
        L.freeze = lambda quota_path=None, gpu=True: seen.setdefault('freeze', (quota_path, gpu))
        try:
            C.quota()
            C.freeze()
        finally:
            L.quota, L.freeze = old_quota, old_freeze
        expected = C.STATE / 'QUOTA001.json'
        self.assertEqual(seen['quota'], expected)
        self.assertEqual(seen['freeze'], (expected, True))

    def test_successor_carries_published_grant_into_new_generation(self):
        import hashlib
        import json
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            src_state, src_private = base / 's_state', base / 's_private'
            tgt_state, tgt_private = base / 't_state', base / 't_private'
            for sub in ('input_publish', 'grant_publish'):
                (src_state / sub).mkdir(parents=True)
            src_private.mkdir()
            (src_state / 'PLAN.json').write_text(json.dumps(
                dict(schema='act-recovery351-launch001.v1', kernel=C.KERNEL,
                     cap_seconds=L.CAP, grant_dataset=C.GRANT_DS,
                     input_dataset='lotus30/act-recovery351-input002', inputs=[],
                     packet=dict(bytes=1, sha256='0' * 64),
                     state=str(src_state), private=str(src_private))))
            for name in ('input_publish/INTENT.json', 'input_publish/READBACK.json',
                         'grant_publish/INTENT.json', 'grant_publish/READBACK.json'):
                (src_state / name).write_text('{}')
            upload = src_private / 'grant/upload'
            upload.mkdir(parents=True)
            body = json.dumps(dict(access_token='fixture', expires_at_epoch=9999999999.0,
                                   scopes=['x'])).encode()
            (upload / 'access.json').write_bytes(body)
            identity = dict(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
            (src_state / 'GRANT_IDENTITY.json').write_text(json.dumps(
                dict(file=identity, expires_at_epoch=9999999999.0)))
            result = C.successor(src_state, src_private, tgt_state, tgt_private)
            plan = read(tgt_state / 'PLAN.json')
            self.assertEqual(result['status'], 'SUCCESSOR_PREPARED_NO_PROVIDER_CALL')
            self.assertEqual(plan['state'], str(tgt_state.relative_to(C.ROOT)))
            self.assertEqual(plan['grant_dataset'], C.GRANT_DS)
            self.assertTrue((tgt_private / 'grant/upload/access.json').is_file())
            self.assertEqual(read(tgt_state / 'GRANT_IDENTITY.json'),
                             read(src_state / 'GRANT_IDENTITY.json'))

    def test_successor_fresh_grant_drops_old_credential(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            src_state, src_private = base / 's_state', base / 's_private'
            tgt_state, tgt_private = base / 't_state', base / 't_private'
            (src_state / 'input_publish').mkdir(parents=True)
            src_private.mkdir()
            (src_state / 'PLAN.json').write_text(json.dumps(
                dict(schema='act-recovery351-launch001.v1', kernel=C.KERNEL,
                     cap_seconds=L.CAP, grant_dataset='lotus30/old-grant',
                     input_dataset='lotus30/act-recovery351-input002',
                     inputs=['a', 'b', 'lotus30/act-recovery351-input002/1',
                             'lotus30/old-grant/1'],
                     packet=dict(bytes=1, sha256='0' * 64),
                     state=str(src_state), private=str(src_private))))
            for name in ('input_publish/INTENT.json', 'input_publish/READBACK.json'):
                (src_state / name).write_text('{}')
            result = C.successor(src_state, src_private, tgt_state, tgt_private,
                                 kernel='lotus30/new-kernel', grant_ds='lotus30/new-grant',
                                 fresh_grant=True)
            plan = read(tgt_state / 'PLAN.json')
            self.assertTrue(result['fresh_grant'])
            self.assertEqual(plan['kernel'], 'lotus30/new-kernel')
            self.assertEqual(plan['grant_dataset'], 'lotus30/new-grant')
            self.assertEqual(plan['inputs'][-1], 'lotus30/new-grant/1')
            self.assertFalse((tgt_state / 'GRANT_IDENTITY.json').exists())
            self.assertFalse((tgt_private / 'grant/upload/access.json').exists())
            self.assertTrue((tgt_private / 'grant/upload/dataset-metadata.json').is_file())

    def test_host_launch_refuses_venv_redirector(self):
        import sys
        old = (sys.prefix, sys.base_prefix, L.HOST_DIR)
        sys.prefix, sys.base_prefix = r'C:\x\venv', r'C:\x\base'
        L.HOST_DIR = Path(tempfile.gettempdir()) / 'nonexistent-host-dir'
        try:
            with self.assertRaises(ValueError):
                L.host_launch()
        finally:
            sys.prefix, sys.base_prefix, L.HOST_DIR = old


if __name__ == '__main__':
    unittest.main()
