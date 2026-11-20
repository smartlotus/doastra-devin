"""Offline protocol tests, real files and threads, no provider/auth/model calls."""
import hashlib
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
import uuid

from research.act_time_20261021.formal_access import PROTOCOL, OWNER, SCOPES, BoundaryPause
from research.act_time_20261021.formal_contract import digest, file_sha, read
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_kaggle_20261026.prepare import ROOT
from research.act_time_kaggle_20261026.revision003.boundary_mailbox import (
    API, DriveContents, MailboxWorker, ExistingWindowsProducer, serve_request,
)
from research.act_time_kaggle_20261026.revision003.closed_boundary_publisher import ClosedBoundaryPublisher


class Response:
    def __init__(self, rows): self.rows = rows
    def json(self): return {'files': self.rows}
    def close(self): pass


class OfflineStore:
    def __init__(self, parent):
        self.api = self
        self.parent = parent
        self.objects = {}
        self.gets = []
        self.duplicate = False
        self.corrupt = False

    def namespace(self, line):
        assert line=='act_time'
        return self.parent

    def put(self, source, line, generation, sha, size):
        raw = Path(source).read_bytes()
        if generation in self.objects and self.objects[generation]['raw'] != raw:
            raise ValueError('Synthetic immutable generation changed')
        identifier = 'SYNTHETIC-' + digest(generation)[:16]
        meta = dict(id=identifier, name=generation + '-' + sha, size=str(size),
                    parents=[self.parent], appProperties=dict(sha256=sha, doastra_line=line))
        self.objects[generation] = dict(raw=raw, meta=meta)
        return dict(file_id=identifier, parent_id=self.parent, sha256=sha, bytes=size,
                    tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')

    def request(self, method, url, **kwargs):
        assert method == 'GET' and url == API + 'files'
        self.gets.append(kwargs['params'])
        marker = kwargs['params']['q'].split("name contains '")[1][:-1]
        rows = [x['meta'] for x in list(self.objects.values()) if x['meta']['name'].startswith(marker)]
        return Response(rows + rows if self.duplicate else rows)

    def verify_bytes(self, identifier, sha, size, output=None):
        raw = next(x['raw'] for x in list(self.objects.values()) if x['meta']['id'] == identifier)
        if self.corrupt or hashlib.sha256(raw).hexdigest() != sha or len(raw) != size:
            raise ValueError('Synthetic provider hash mismatch')
        if output is not None: output.write(raw)
        return len(raw)


class MailboxTests(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / 'reports/act_time_kaggle_20261026/revision003/offline_fixtures' / uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.cloud = self.root / 'cloud'; self.cloud.mkdir()
        self.parent = '1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO'
        self.store = OfflineStore(self.parent)
        self.mailbox = DriveContents(self.store, '/content/acttime-mailbox-synthetic', 'SYNTHETIC-BOOT', self.parent)
        self.identity = dict(protocol=PROTOCOL, scope_id='ACT-TIME-FORMAL36-001', owner_thread=OWNER,
            contract_sha256='1'*64, data_manifest_sha256='2'*64, model_manifest_sha256='3'*64,
            endpoint='SYNTHETIC-KAGGLE', notebook_uuid='SYNTHETIC-BOOT', namespace_parent_id=self.parent)
        self.initial = self.cloud / 'private/initial.json'
        self.guard = self.root / 'guard.json'
        value = dict(access_token='SYNTHETIC-NOT-A-TOKEN', expires_at_epoch=time.time()+3600, scopes=sorted(SCOPES))
        durable_new(self.initial, value); durable_new(self.guard, value)
        self.store.private=self.root/'store-private'
        durable_new(self.store.private/'namespaces.json',{'act_time':{'id':self.parent,'status':'READY'}})
        self.store.auth=SimpleNamespace(path=self.initial)
        self.produced = 0; self.notices = []
        def probe(rid):
            path = self.cloud / 'probes' / (rid+'.json')
            durable_new(path, dict(self.identity, request_id=rid))
            return self.store.put(path, 'act_time', 'probe-'+rid, file_sha(path), path.stat().st_size)
        self.worker = MailboxWorker(self.cloud, self.identity, self.store.auth, probe,
                                    mailbox=self.mailbox, required_seconds=120, wait_seconds=5,
                                    request_notice=self.notices.append)

    def producer(self, audit, minimum):
        self.produced += 1
        path = self.root / ('short-' + str(self.produced) + '.json')
        durable_new(path, dict(access_token='SYNTHETIC-ROTATED-'+str(self.produced),
                              expires_at_epoch=time.time()+3600, scopes=sorted(SCOPES)))
        durable_new(audit, dict(synthetic=True, minimum=minimum))
        return path

    def serve(self, rid):
        return serve_request(rid, mailbox=self.mailbox, identity=self.identity, private=self.root/'host',
                             guard_access=self.guard, producer=self.producer, protect_fn=lambda p: None)

    def round(self, unit):
        result = {}
        def execute():
            try: result['value'] = self.worker.boundary(unit)
            except BaseException as exc: result['error'] = exc
        rid = f'{self.worker.sequence + 1:03d}-' + digest(unit)[:16]
        thread = threading.Thread(target=execute); thread.start()
        end = time.monotonic()+8
        # Wait for exact request locator published after actual mailbox put.
        while not self.notices or self.notices[-1] != rid:
            if not thread.is_alive() or time.monotonic() > end: break
            time.sleep(.01)
        complete = False
        while time.monotonic() < end and not complete:
            try: complete = self.serve(rid)
            except FileNotFoundError: pass
            if 'error' in result: break
            time.sleep(.02)
        thread.join(6)
        if 'error' in result: raise result['error']
        self.assertFalse(thread.is_alive()); self.assertTrue(complete)
        self.assertEqual(file_sha(self.guard), file_sha(self.worker.auth.path))
        return result['value']

    def test_two_same_boot_boundaries_complete_original_handshake(self):
        first = self.round('before-qualification')
        second = self.round('before-formal-unit')
        self.assertNotEqual(first['request_id'], second['request_id'])
        self.assertEqual(self.produced, 2)
        self.assertEqual(self.worker.sequence, 2)
        self.assertTrue(self.serve(second['request_id']))
        self.assertEqual(self.produced, 2)

    def test_old_grant_expiry_stops_before_request(self):
        value = read(self.initial); value['expires_at_epoch'] = time.time()+70
        self.initial.write_text(json.dumps(value))
        with self.assertRaises(BoundaryPause): self.worker.boundary('no-start')
        self.assertEqual(self.worker.sequence, 0); self.assertEqual(self.store.objects, {})

    def test_old_boot_mailbox_does_not_resolve_new_boot(self):
        self.mailbox.upload(self.guard, self.mailbox.base+'/private/bootstrap.json')
        foreign = DriveContents(self.store, self.mailbox.base, 'DIFFERENT-BOOT', self.parent)
        with self.assertRaises(FileNotFoundError): foreign.download(foreign.base+'/private/bootstrap.json', self.root/'back.json')

    def test_ambiguous_or_corrupt_provider_bytes_rejected(self):
        path = self.mailbox.base+'/private/bootstrap.json'
        self.mailbox.upload(self.guard, path)
        self.store.duplicate = True
        with self.assertRaisesRegex(ValueError, 'Ambiguous'): self.mailbox.download(path, self.root/'back.json')
        self.store.duplicate = False; self.store.corrupt = True
        with self.assertRaisesRegex(ValueError, 'hash mismatch'): self.mailbox.download(path, self.root/'back.json')

    def test_master_shape_never_uploaded(self):
        path = self.root/'SYNTHETIC_MASTER.json'
        durable_new(path, dict(refresh_token='SYNTHETIC', client_secret='SYNTHETIC'))
        with self.assertRaises(ValueError): self.mailbox.upload(path, self.mailbox.base+'/private/access.json')
        self.assertEqual(self.store.objects, {})

    def test_original_exporter_abi_and_short_schema(self):
        calls = []
        def exporter(target, audit, *, minimum, cached_only):
            calls.append(dict(minimum=minimum, cached_only=cached_only))
            durable_new(target, dict(access_token='SYNTHETIC', expires_at_epoch=time.time()+3600, scopes=sorted(SCOPES)))
            return dict(status='ACCESS_ONLY_EXPORTED_ACTUAL_PROVIDER_METADATA_PASS')
        producer = ExistingWindowsProducer(self.root/'synthetic_project', export_fn=exporter)
        target = producer(self.root/'unused-audit.json', 300)
        self.assertEqual(calls, [dict(minimum=300, cached_only=False)])
        self.assertEqual(set(read(target)), {'access_token','expires_at_epoch','scopes'})

    def test_publish_after_open_does_not_claim_closed_boundary(self):
        path = self.root/'SYNTHETIC_OPEN.json'; durable_new(path, dict(unit='synthetic'))
        publisher = ClosedBoundaryPublisher(self.store, 'synthetic-generation', self.worker)
        receipt = publisher.put(path, 'open')
        self.assertEqual(self.worker.sequence, 0)
        self.assertEqual(self.notices, [])
        self.assertEqual(receipt['sha256'], file_sha(path))

    def publish_request(self, valid_until):
        rid = '001-' + digest('synthetic')[:16]
        path = self.root/'SYNTHETIC_REQUEST.json'
        durable_new(path, dict(self.identity, request_id=rid, unit='synthetic',
            previous_sha256=file_sha(self.guard), required_validity_seconds=120,
            pending_objects=0, unit_open=False, scientific_write_inflight=False, valid_until=valid_until))
        self.mailbox.upload(path, self.mailbox.base+'/REQUEST_'+rid+'.json')
        return rid

    def test_expired_host_request_never_exports(self):
        rid = self.publish_request(time.time()-1)
        with self.assertRaisesRegex(ValueError, 'safe ACT boundary'): self.serve(rid)
        self.assertEqual(self.produced, 0)

    def test_ambiguous_offer_no_refresh_or_upload_replay(self):
        rid = self.publish_request(time.time()+30)
        original_put = self.store.put
        offer_generation = self.mailbox.generation(self.mailbox.base+'/OFFER_'+rid+'.json')
        def ambiguous(source, line, generation, sha, size):
            result = original_put(source, line, generation, sha, size)
            if generation == offer_generation: raise TimeoutError('Synthetic lost write acknowledgement')
            return result
        self.store.put = ambiguous
        with self.assertRaises(TimeoutError): self.serve(rid)
        count = len(self.store.objects)
        with self.assertRaisesRegex(RuntimeError, 'no refresh/upload replay'): self.serve(rid)
        self.assertEqual(self.produced, 1)
        self.assertEqual(len(self.store.objects), count)

    def test_wrong_store_namespace_refused_before_token_write(self):
        (self.store.private/'namespaces.json').write_text(json.dumps({'act_time':{'id':'FOREIGN','status':'READY'}}))
        with self.assertRaisesRegex(ValueError,'before write'):
            self.mailbox.upload(self.guard,self.mailbox.base+'/private/access.json')
        self.assertEqual(self.store.objects,{})

    def test_publisher_wrong_namespace_refused_before_put(self):
        publisher=ClosedBoundaryPublisher(self.store,'synthetic',self.worker)
        self.store.parent='FOREIGN'
        with self.assertRaisesRegex(ValueError,'before write'):publisher.put(self.guard,'probe')
        self.assertEqual(self.store.objects,{})

    def test_worker_auth_must_be_same_object(self):
        with self.assertRaisesRegex(ValueError,'share'):
            MailboxWorker(self.cloud,self.identity,SimpleNamespace(path=self.initial),lambda x:None,
                          mailbox=self.mailbox,required_seconds=120)


if __name__ == '__main__': unittest.main()
