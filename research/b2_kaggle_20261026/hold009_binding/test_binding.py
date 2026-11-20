"""Synthetic transport/host tests only. No credentials, native or provider calls."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(HERE)]
import binding
import build

REPORT=ROOT/'reports/b2_kaggle_20261026/hold009_binding'
REPORT.mkdir(parents=True,exist_ok=True)

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=Path(tempfile.mkdtemp(prefix='synthetic_',dir=REPORT))
        (self.tmp/'SYNTHETIC_ONLY').write_text('No actual provider/grant/native calls')
        self.old=binding.load_old(HERE.parent/'hold008_launch')
        self.intent=dict(schema='b2.hold009.intent.v1',nonce='a'*32,ref='lotus30/b2-hold009-synthetic',
            namespace_parent_id='syntheticparent',hold008_manifest_sha256=binding.OLD_MANIFEST,
            launch_config={'owner':self.old.ROOT_OWNER,'cpu_only':True,'output':str(self.tmp/'science')})
        self.provider=dict(kernel_id=123,version=1,ref=self.intent['ref'])
        common=dict(self.provider,owner=self.old.ROOT_OWNER)
        assets=self.old.read(self.old.HERE/'ASSETS.json')
        self.receipts={
            'provider':dict(common,kind='ROOT_ACTUAL_PROVIDER',source_verified=True,accelerator='none',observed_epoch=1000,started_epoch=1000,hard_deadline_epoch=3400),
            'resource':dict(common,kind='ROOT_ACTUAL_RESOURCE',cpu_only=True,render_slot_exclusive=True,hard_deadline_epoch=3400),
            'storage':dict(common,kind='ROOT_ACTUAL_STORAGE',output_cap_bytes=512*1024**2,persistence='KAGGLE_OUTPUT_ROOT_COLLECTION_REQUIRED',hard_deadline_epoch=3400),
            'short_grant':dict(common,kind='ROOT_ACTUAL_SHORT_GRANT',issued_epoch=1000,expires_at_epoch=3400,native_authorized=True,
                plan_sha256=assets['plan_sha256'],freeze_sha256=assets['freeze_sha256'],source_packet_sha256=assets['source_packet']['sha256'])}
        self.envelope=dict(schema='b2.hold009.binding.v1',intent_sha256=binding.digest(self.intent),notebook_sha256='f'*64,
            provider=self.provider,receipts=self.receipts,source_snapshot_sha256='b'*64)

    def test_intent_has_no_future_vm_identity_and_host_actual_source(self):
        intent_path=self.tmp/'intent.json';binding.write(intent_path,self.intent)
        mounts={k:'/kaggle/input/synthetic/'+k for k in ('bundle','intent','old_bundle','transport','bootstrap')}
        mounts['bootstrap_sha256']='c'*64
        notebook=self.tmp/'notebook.ipynb';build.notebook(intent_path,mounts,notebook)
        life=self.tmp/'life';life.mkdir()
        binding.write(life/'INTENT.json',dict(notebook_sha256=binding.sha(notebook),budget_seconds=2400))
        binding.write(life/'SUBMISSION.json',self.provider)
        (life/'BINDING_INTENT.json').write_text(json.dumps(self.intent,sort_keys=True,separators=(',',':')))
        meta=dict(id=123,currentVersionNumber=1,ref=self.provider['ref'],isPrivate=True,enableGpu=False,enableTpu=False)
        view=dict(metadata=meta,blob=dict(source=notebook.read_text()))
        snapshot=dict(before=view,after=copy.deepcopy(view),status={'status':'RUNNING'})
        result=binding.host_envelope(self.intent,lifecycle=life,snapshot=snapshot,notebook=notebook,receipts=self.receipts)
        self.assertEqual(result['provider'],self.provider)
        snapshot['after']['metadata']['currentVersionNumber']=2
        with self.assertRaises(ValueError):binding.host_envelope(self.intent,lifecycle=life,snapshot=snapshot,notebook=notebook,receipts=self.receipts)

    def test_receive_original_store_metadata_and_full_hash_abi(self):
        raw=json.dumps(self.envelope).encode();h=__import__('hashlib').sha256(raw).hexdigest()
        row=dict(id='file',name=binding.generation(self.intent)+'-'+h,size=str(len(raw)),parents=['syntheticparent'],appProperties={'sha256':h,'doastra_line':'b2'})
        rows=[row]
        api=SimpleNamespace(metadata=lambda _:dict(mimeType='application/vnd.google-apps.folder',appProperties={'doastra_line':'b2'}),
            request=lambda *a,**kw:SimpleNamespace(json=lambda:{'files':rows},close=lambda:None),
            verify_bytes=lambda fid,expected,n,stream:stream.write(raw))
        self.assertEqual(binding.receive_once(api,self.intent),self.envelope)
        rows.append(row)
        with self.assertRaises(ValueError):binding.receive_once(api,self.intent)

    def test_publish_refuses_unbound_before_original_put(self):
        calls=[];binding.write(self.tmp/'namespaces.json',{})
        p=self.tmp/'envelope.json';binding.write(p,self.envelope)
        store=SimpleNamespace(private=self.tmp,put=lambda *a:calls.append(a))
        with self.assertRaises(ValueError):binding.publish(store,self.intent,p)
        self.assertEqual(calls,[])
        (self.tmp/'namespaces.json').write_text(json.dumps({'b2':{'status':'READY','id':'syntheticparent'}}))
        store.put=lambda *a:(calls.append(a) or dict(parent_id='syntheticparent',tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
        binding.publish(store,self.intent,p);self.assertEqual(calls[0][1],'b2')

    def test_actual_008_admission_no_provider_expiry_or_secret_bypass(self):
        for mutate in (lambda e:e['receipts']['provider'].update(source_verified=False),
                       lambda e:e['receipts']['short_grant'].update(access_token='SYNTHETIC_NOT_SECRET'),
                       lambda e:e['receipts']['provider'].update(started_epoch=0)):
            value=copy.deepcopy(self.envelope);mutate(value)
            d=Path(tempfile.mkdtemp(dir=self.tmp))
            with self.assertRaises(ValueError):binding.bind(self.old,self.intent,value,d,1000)

    def test_wait_charged_to_setup_and_exact_single_entry(self):
        now=[1000.];calls=[]
        def prepare(*args,**kwargs):
            self.assertEqual(args[3],1360);calls.append('prepare');return 'FAKE',{}
        def runner(c,**kw):
            self.assertEqual(c['provider'],self.provider)
            kw['prepare'](c,{},self.tmp,1500)
            calls.append('science-fake');return 'FAKE_ONLY'
        private=self.tmp/'private'
        with patch.object(binding,'receive_once',side_effect=[FileNotFoundError(),self.envelope]),patch.object(self.old,'prepare_environment',prepare):
            result=binding.execute(self.old,self.intent,None,private,clock=lambda:now[0],mono=lambda:now[0],sleep=lambda n:now.__setitem__(0,now[0]+n),runner=runner)
        self.assertEqual(result,'FAKE_ONLY');self.assertEqual(calls,['prepare','science-fake'])
        self.assertEqual(binding.read(private/'BINDING_ACCOUNTING.json')['binding_elapsed_seconds'],3)
        with self.assertRaises(FileExistsError):binding.execute(self.old,self.intent,None,private)

    def test_missing_channel_times_out_without_entry(self):
        now=[1000.];calls=[]
        with patch.object(binding,'receive_once',side_effect=FileNotFoundError()):
            with self.assertRaises(RuntimeError):binding.execute(self.old,self.intent,None,self.tmp/'private',clock=lambda:now[0],mono=lambda:now[0],sleep=lambda n:now.__setitem__(0,now[0]+n),runner=lambda *a,**k:calls.append(1))
        self.assertEqual(now[0],1360);self.assertEqual(calls,[])

if __name__=='__main__':unittest.main(verbosity=2)
