import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

from research.mx_formal_archive_20261024.access_host import Exchange, PRODUCER_SHA
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic, read, sha
from .binding import HostContents, MailboxBoundaryAccess, installed_worker, BoundaryAccess
from .mailbox import MXDriveContents, PARENT

ROOT = Path(__file__).resolve().parents[3]


class MemoryMailbox:
    """Isolated byte fixture, never a provider receipt source."""
    base = '/mx-fixture'
    def __init__(self, store): self.store = store; self.objects = {}
    def upload(self, local, remote):
        raw = Path(local).read_bytes()
        if remote in self.objects and self.objects[remote] != raw: raise ValueError('Changed immutable generation')
        self.objects[remote] = raw
    def download(self, remote, local):
        if remote not in self.objects: raise FileNotFoundError(remote)
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        with Path(local).open('xb') as output: output.write(self.objects[remote])


class BindingTests(unittest.TestCase):
    def setUp(self):
        base = ROOT/'reports/mx_kaggle_20261026/private_exchange001/fixtures'
        base.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(dir=base))

    def test_original_worker_and_host_two_rounds(self):
        root = self.root; active = root/'worker-private/access.json'; active.parent.mkdir()
        initial = dict(access_token='SYNTHETIC_FIXTURE_ONLY', expires_at_epoch=time.time()+200, scopes=[])
        atomic(active, initial); guard=root/'guard/access.json'; guard.parent.mkdir(); atomic(guard, initial)
        registration=root/'registration.json'
        atomic(registration, dict(execution_contract_sha256='fixture-contract', producer_sha256=PRODUCER_SHA))
        auth=SimpleNamespace(path=active)
        class Store:
            api=SimpleNamespace(auth=auth)
            def put(self, path, line, generation, checksum, size):
                return dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK', parent_id=PARENT,
                            line='mx01', bytes=size, sha256=checksum, file_id='FIXTURE_NOT_PROVIDER')
        store=Store(); mailbox=MemoryMailbox(store); run=root/'run';run.mkdir()
        cfg=dict(endpoint='fixture-endpoint',contract_sha256='fixture-contract',access_path=str(active),
                 exchange_base=str(root/'exchange'),next_unit_validity_seconds=dict(initial=300,step=2000),
                 exchange_timeout_seconds=40,save_reserve_seconds=60,host_private=str(root/'host-private'),
                 guard_active_path=str(guard),registration_path=str(registration),route_mode='FIXTURE',
                 remote_exchange_base=mailbox.base+'/exchange',remote_private=mailbox.base+'/private',
                 remote_active_path=mailbox.base+'/private/active.json')
        class Producer:
            count=0
            def validate_registration(self, value): pass
            def export_mx01(self, audit, **kwargs):
                self.count+=1
                target=root/'.runtime/drive_transport_20261021/private/short/access-mx01.json'
                target.parent.mkdir(parents=True,exist_ok=True)
                value=dict(access_token='SYNTHETIC_ROTATION_'+str(self.count),expires_at_epoch=time.time()+1000+self.count*1000,scopes=[])
                target.write_text(json.dumps(value))
                return dict(status='MX01_ACCESS_V1_READY',access_path=str(target),access_sha256=sha(target),access_bytes=target.stat().st_size,expires_at_epoch=value['expires_at_epoch'])
        producer=Producer(); contents=HostContents(mailbox,cfg['remote_active_path'])
        host=Exchange(root,cfg,contents,producer,lambda p:p['bytes'],lambda *a,**k:None,qualification=True)
        worker=MailboxBoundaryAccess(cfg,run,auth,store,mailbox=mailbox,sleep=lambda _:time.sleep(.005))
        for kind, unit in [('initial','INIT'),('step','STEP1')]:
            # A second independent event requires more validity than the first grant.
            if kind=='step': cfg['next_unit_validity_seconds']['step']=2500
            result=[]; errors=[]
            def work():
                try: result.append(worker.boundary(kind,unit))
                except BaseException as exc: errors.append(exc)
            thread=threading.Thread(target=work);thread.start()
            limit=time.monotonic()+3
            while thread.is_alive() and time.monotonic()<limit:
                state=run/'STATE.json'
                try: observed=read(state) if state.exists() else {}
                except PermissionError: observed={}  # Windows atomic-replace race in the fixture observer.
                if observed.get('stage')=='NEED_ACCESS':
                    rid=observed['request_id']
                    # Like runtime's post-upload notice, never consume STATE
                    # before the original immutable REQUEST exists remotely.
                    if mailbox.base+'/exchange/'+rid+'/REQUEST.json' in mailbox.objects:
                        contents.tick(host,rid)
                time.sleep(.005)
            thread.join(timeout=1)
            self.assertFalse(thread.is_alive());self.assertEqual(errors,[])
            self.assertEqual(result[0]['status'],'NEXT_UNIT_ACCESS_READY')
            self.assertEqual(sha(active),sha(guard))
        self.assertEqual(producer.count,2)
        self.assertEqual(len([x for x in mailbox.objects if '/private/active_' in x]),2)

    def test_context_restores_original_and_refuses_nested(self):
        from research.act_time_mix_20261021.formal_v1 import access_worker
        with installed_worker(lambda store: None):
            with self.assertRaises(ValueError):
                with installed_worker(lambda store:None): pass
        self.assertIs(access_worker.BoundaryAccess,BoundaryAccess)

    def test_namespace_mismatch_before_any_provider_call(self):
        private=self.root/'store';private.mkdir();atomic(private/'namespaces.json',{'act_time':dict(status='READY',id=PARENT)})
        store=SimpleNamespace(private=private,namespace=lambda _:self.fail('must reject before namespace/provider'))
        mailbox=MXDriveContents(store,'/mx','fixture-boot')
        with self.assertRaises(ValueError):mailbox.download('/mx/REQUEST.json',self.root/'target')
        with self.assertRaises(ValueError):mailbox.generation('/mx/../outside')

    def test_master_private_slot_rejected_before_put(self):
        private=self.root/'store';private.mkdir();atomic(private/'namespaces.json',{'mx01':dict(status='READY',id=PARENT)})
        store=SimpleNamespace(private=private,namespace=lambda _:PARENT,put=lambda *a:self.fail('no upload'))
        mailbox=MXDriveContents(store,'/mx','fixture-boot');secret=self.root/'fake.json'
        atomic(secret,dict(access_token='FIXTURE',refresh_token='FIXTURE',expires_at_epoch=time.time()+1000,scopes=[]))
        with self.assertRaises(ValueError):mailbox.upload(secret,'/mx/private/candidate.json')

    def test_download_provider_metadata_and_byte_contract(self):
        private=self.root/'store';private.mkdir();atomic(private/'namespaces.json',{'mx01':dict(status='READY',id=PARENT)})
        raw=b'{"request_id":"fixture"}';checksum=hashlib.sha256(raw).hexdigest();rows=[]
        class Reply:
            def json(self):return dict(files=rows)
            def close(self):pass
        class API:
            def request(self,*a,**k):return Reply()
            def verify_bytes(self,identity,expected,size,out):
                self_identity=(identity,expected,size)
                if self_identity != ('FIXTURE',checksum,len(raw)):raise ValueError('Fixture metadata mismatch')
                out.write(raw);return len(raw)
        store=SimpleNamespace(private=private,namespace=lambda _:PARENT,api=API())
        mailbox=MXDriveContents(store,'/mx','fixture-boot');path='/mx/exchange/r/REQUEST.json'
        meta=dict(id='FIXTURE',name=mailbox.generation(path)+'-'+checksum,size=len(raw),parents=[PARENT],
                  appProperties=dict(sha256=checksum,doastra_line='mx01'))
        rows.append(meta);target=self.root/'downloaded.json'
        mailbox.download(path,target);self.assertEqual(target.read_bytes(),raw)
        mailbox.download(path,target)  # Exact immutable replay only.
        rows.append(dict(meta))
        with self.assertRaises(ValueError):mailbox.download(path,self.root/'duplicate.json')
        rows.pop();meta['appProperties']['doastra_line']='act_time'
        with self.assertRaises(ValueError):mailbox.download(path,self.root/'wrong-line.json')

    def test_host_active_projection_requires_exact_request(self):
        mailbox=MemoryMailbox(None);contents=HostContents(mailbox,'/mx-fixture/private/active.json')
        with self.assertRaises(ValueError):contents.download(contents.remote_active_path,self.root/'target')
        contents.rid='r1';mailbox.objects['/mx-fixture/private/active_r1.json']=b'{}'
        contents.download(contents.remote_active_path,self.root/'target')
        self.assertEqual((self.root/'target').read_bytes(),b'{}')

if __name__=='__main__':unittest.main()
