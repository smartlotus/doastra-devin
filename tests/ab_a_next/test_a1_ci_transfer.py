"""Offline A1 profile/archival tests; no credentials or provider calls."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('a1_ci_transfer', ROOT/'research/ab_a_next/a1_ci_transfer.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
base_path = ROOT/'research/ab_a_next/ab_a_transfer_base.py'
if not base_path.exists():
    base_path = ROOT.parents[1]/'.runtime/ab_a_native_env/research/ab_a/a02_ci_transfer.py'
BASE = worker.load_base(base_path)


def digest(body):
    return hashlib.sha256(body).hexdigest()


def fixture(partial=False):
    bodies = {'INPUTS.json': json.dumps({'run_id': worker.RUN_ID}).encode(), 'cloud_journal_audit.py': b'# inert fixture\n'}
    if not partial:
        bodies['POPULATION_AUDIT_001.json'] = b'{"rows":[]}'
    compute = dict(run_id=worker.RUN_ID, automatic_replay=False, native_calls=0, policy_queries=0,
                   optimizer_updates=0, model_loads=0, pins_sha256=digest(bodies['INPUTS.json']),
                   source_sha256=digest(bodies['cloud_journal_audit.py']),
                   status='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING' if partial else 'CPU_COMPUTED_DURABLE_UPLOAD_PENDING')
    bodies['COMPUTE.json'] = json.dumps(compute).encode()
    inventory = lambda: [dict(name=n, bytes=len(b), sha256=digest(b)) for n, b in bodies.items()]
    bodies['MANIFEST.json'] = json.dumps({'files': inventory()}).encode()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as archive:
        for name, body in bodies.items():
            info = tarfile.TarInfo(name); info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    payload = stream.getvalue()
    archive = dict(name=f'doastra_{worker.RUN_ID}_{digest(payload)[:16]}.tar.gz', bytes=len(payload),
                   sha256=digest(payload), files=inventory())
    proof = {k: archive[k] for k in ('name', 'bytes', 'sha256')}
    value = dict(source_url='https://www.kaggle.com/example',
        upload_url='https://www.googleapis.com/upload/drive/v3/files?upload_id=test',
        drive_access_token='synthetic-token-only-for-tests', drive_expiry_epoch=time.time()+3600,
        archive=archive, folder_id='synthetic_folder_123', drive_file_id='synthetic_object_123', run_id=worker.RUN_ID,
        prep=dict(ref=worker.REF, kernel_id=123, version=1, provider_status='COMPLETE', source_sha256='a'*64,
                  run_id=worker.RUN_ID, automatic_replay=False, compact_names=['COMPUTE.json'], archive=proof),
        compact_results=[next(row for row in archive['files'] if row['name']=='COMPUTE.json')])
    return value, payload


class Response(io.BytesIO):
    def __init__(self, body):
        super().__init__(body)
        self.status = 200
        self.headers = {'Content-Length': str(len(body))}


class TransferTests(unittest.TestCase):
    def parse(self, value):
        return worker.parse_spec(json.dumps(value), BASE)

    def test_exact_profile_and_partial_archive_allowed(self):
        for partial in (False, True):
            value, payload = fixture(partial)
            self.parse(value)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'fixture.tar.gz'; path.write_bytes(payload)
                worker.verify_payload(path, value, BASE)

    def test_wrong_run_ref_status_or_replay_rejected(self):
        original, _ = fixture()
        for field, value in [('run_id', 'ab_a_a04_pair_20261111_002'), ('ref', worker.REF+'x'),
                             ('provider_status', 'RUNNING'), ('automatic_replay', True)]:
            invalid = copy.deepcopy(original)
            (invalid if field=='run_id' else invalid['prep'])[field] = value
            with self.subTest(field=field), self.assertRaises(BASE.TransferError):
                self.parse(invalid)

    def test_missing_unsafe_duplicate_or_large_member_rejected(self):
        original, _ = fixture()
        variants = []
        bad = copy.deepcopy(original); bad['archive']['files'] = bad['archive']['files'][1:]; variants.append(bad)
        for name in ['../COMPUTE.json', '/COMPUTE.json', 'x\\COMPUTE.json', 'checkpoint.pkl', 'AUDIT_COMPUTE_RECEIPT.json']:
            bad = copy.deepcopy(original); bad['archive']['files'][0]['name'] = name; variants.append(bad)
        bad = copy.deepcopy(original); bad['archive']['files'].append(bad['archive']['files'][0]); variants.append(bad)
        bad = copy.deepcopy(original); bad['archive']['files'][0]['bytes'] = 512*1024+1; variants.append(bad)
        for bad in variants:
            with self.assertRaises(BASE.TransferError): self.parse(bad)

    def test_compute_compact_not_outer_receipt_and_limits(self):
        original, _ = fixture()
        for mutate in [lambda x: x['prep'].update(compact_names=['AUDIT_COMPUTE_RECEIPT.json']),
                       lambda x: x.update(compact_results=[]),
                       lambda x: x['archive'].update(bytes=8*1024**2+1),
                       lambda x: x['compact_results'][0].update(bytes=16*1024+1)]:
            invalid = copy.deepcopy(original); mutate(invalid)
            with self.assertRaises(BASE.TransferError): self.parse(invalid)

    def test_url_expiry_and_archive_binding_rejected(self):
        original, _ = fixture()
        for mutate in [lambda x: x.update(source_url='https://untrusted.example/archive'),
                       lambda x: x.update(upload_url='https://untrusted.example/upload?upload_id=x'),
                       lambda x: x.update(drive_expiry_epoch=0),
                       lambda x: x['prep']['archive'].update(sha256='b'*64)]:
            invalid = copy.deepcopy(original); mutate(invalid)
            with self.assertRaises(BASE.TransferError): self.parse(invalid)

    def test_member_corruption_rejected_before_upload(self):
        value, payload = fixture()
        invalid = copy.deepcopy(value); invalid['archive']['files'][0]['sha256'] = 'b'*64
        with patch.object(BASE, 'source_response', return_value=Response(payload)), patch.object(BASE, 'upload_archive') as upload:
            with self.assertRaises(BASE.TransferError): worker.transfer(invalid, object(), BASE)
            upload.assert_not_called()

    def test_hash_valid_but_invalid_internal_manifest_or_compute_rejected(self):
        for member, field, replacement in [('MANIFEST.json', 'files', []),
                ('COMPUTE.json', 'run_id', 'wrong-run'), ('COMPUTE.json', 'model_loads', 1),
                ('COMPUTE.json', 'pins_sha256', 'b'*64)]:
            value, payload = fixture()
            with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive:
                bodies = {item.name: archive.extractfile(item).read() for item in archive}
            changed = json.loads(bodies[member]); changed[field] = replacement
            bodies[member] = json.dumps(changed).encode()
            if member != 'MANIFEST.json':
                bodies['MANIFEST.json'] = json.dumps({'files': [dict(name=n, bytes=len(b), sha256=digest(b))
                    for n, b in bodies.items() if n != 'MANIFEST.json']}).encode()
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode='w:gz') as archive:
                for name, body in bodies.items():
                    info = tarfile.TarInfo(name); info.size = len(body)
                    archive.addfile(info, io.BytesIO(body))
            payload = stream.getvalue()
            value['archive'].update(bytes=len(payload), sha256=digest(payload),
                name=f'doastra_{worker.RUN_ID}_{digest(payload)[:16]}.tar.gz',
                files=[dict(name=n, bytes=len(b), sha256=digest(b)) for n, b in bodies.items()])
            value['prep']['archive'] = {k: value['archive'][k] for k in ('name', 'bytes', 'sha256')}
            value['compact_results'] = [next(row for row in value['archive']['files'] if row['name']=='COMPUTE.json')]
            self.parse(value)
            with patch.object(BASE, 'source_response', return_value=Response(payload)), patch.object(BASE, 'upload_archive') as upload:
                with self.subTest(member=member, field=field), self.assertRaises(BASE.TransferError):
                    worker.transfer(value, object(), BASE)
                upload.assert_not_called()

    def test_fake_transfer_full_readback_proof(self):
        value, payload = fixture(partial=True)
        self.parse(value)
        meta = dict(id=value['drive_file_id'], name=value['archive']['name'], parents=[value['folder_id']],
                    size=str(len(payload)), trashed=False, sha256Checksum=digest(payload))
        def response(_opener, url, **_kwargs):
            return Response(payload if url.endswith('alt=media') else json.dumps(meta).encode())
        with patch.object(BASE, 'source_response', return_value=Response(payload)), \
             patch.object(BASE, 'upload_archive') as upload, patch.object(BASE, 'request', side_effect=response):
            receipt = worker.transfer(value, object(), BASE)
        upload.assert_called_once()
        self.assertEqual(receipt['uploaded']['provider_readback'], 'FULL_BYTE_SHA256_PASS')
        self.assertEqual(receipt['compute']['run_id'], worker.RUN_ID)
        self.assertEqual(receipt['compact_results'], value['compact_results'])
        self.assertFalse(receipt['automatic_replay'])

    def test_wrong_drive_readback_never_returns_success_receipt(self):
        value, payload = fixture()
        with patch.object(BASE, 'source_response', return_value=Response(payload)), \
             patch.object(BASE, 'upload_archive'), patch.object(BASE, 'request', return_value=Response(b'{"id":"wrong"}')):
            with self.assertRaises(BASE.TransferError): worker.transfer(value, object(), BASE)


if __name__ == '__main__':
    unittest.main()
