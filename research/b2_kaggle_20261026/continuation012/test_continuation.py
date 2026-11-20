"""Offline synthetic admission fixtures, never provider receipts or launch tickets."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import prepare
import root_actions

class Tests(unittest.TestCase):
    def test_real_payload_alias_preserves_logical_library_and_all_bytes(self):
        original=prepare.read(prepare.ROOT/'reports/b2_kaggle_20261026/launch011/draft001/PUBLIC_ASSET_MAPPING.json')['files']
        current=prepare.read(prepare.OUT/'draft001/PUBLIC_ASSET_MAPPING.json')['files']
        self.assertEqual(set(original)-set(current),{'libstdc++.so.6.0.33'})
        self.assertEqual(set(current)-set(original),{'libstdc.so.6.0.33'})
        for name,row in original.items():
            if name=='INTENT.json':continue
            alias='libstdc.so.6.0.33' if name=='libstdc++.so.6.0.33' else name
            self.assertEqual(row,current[alias])
            prepare.consume.verify(current[alias]['path'],current[alias])
        old=prepare.read(prepare.ROOT/'reports/b2_kaggle_20261026/launch011/draft001/INTENT.json')
        new=prepare.read(prepare.OUT/'draft001/INTENT.json')
        logical=next(k for k in new['launch_config']['libraries'] if k.endswith('libstdc++.so.6.0.33'))
        old['launch_config']['libraries'][logical]=old['launch_config']['libraries'][logical].replace('libstdc++','libstdc')
        self.assertEqual(old,new)
        with self.assertRaisesRegex(ValueError,'FINAL_STAGE'):
            root_actions.actions().check(prepare.OUT/'draft001')

    def fixture(self):
        d=Path(tempfile.mkdtemp(prefix='synthetic_',dir=prepare.OUT))
        (d/'SYNTHETIC_ONLY').write_text('Offline fixture; no actual provider/credential/grant. Not an admission ticket.')
        builder=prepare.consume.load_frozen_builder();b=builder.binding;old=b.load_old(prepare.OLD)
        intent=prepare.read(prepare.OUT/'draft001/INTENT.json')
        intent.update(nonce='a'*32,ref='lotus30/b2-synthetic-only',namespace_parent_id='syntheticonly')
        prepare.save(d/'INTENT.json',intent)
        mounts={k:'/kaggle/input/synthetic/'+k for k in ('bundle','intent','old_bundle','transport','bootstrap')}
        mounts['bootstrap_sha256']='c'*64
        builder.notebook(d/'INTENT.json',mounts,d/'notebook.ipynb')
        provider=dict(kernel_id=123,version=1,ref=intent['ref']);common=dict(provider,owner=old.ROOT_OWNER)
        assets=prepare.read(prepare.OLD/'ASSETS.json')
        receipts=dict(provider=dict(common,kind='ROOT_ACTUAL_PROVIDER',source_verified=True,accelerator='none',observed_epoch=1000,started_epoch=1000,hard_deadline_epoch=3400),
            resource=dict(common,kind='ROOT_ACTUAL_RESOURCE',cpu_only=True,render_slot_exclusive=True,hard_deadline_epoch=3400),
            storage=dict(common,kind='ROOT_ACTUAL_STORAGE',output_cap_bytes=512*1024**2,persistence='KAGGLE_OUTPUT_ROOT_COLLECTION_REQUIRED',hard_deadline_epoch=3400),
            short_grant=dict(common,kind='ROOT_ACTUAL_SHORT_GRANT',issued_epoch=1000,expires_at_epoch=3400,native_authorized=True,
                plan_sha256=assets['plan_sha256'],freeze_sha256=assets['freeze_sha256'],source_packet_sha256=assets['source_packet']['sha256']))
        life=d/'lifecycle';life.mkdir()
        prepare.save(life/'INTENT.json',dict(notebook_sha256=prepare.sha(d/'notebook.ipynb'),budget_seconds=2400))
        prepare.save(life/'SUBMISSION.json',provider)
        (life/'BINDING_INTENT.json').write_text(json.dumps(intent,sort_keys=True,separators=(',',':')))
        view=dict(metadata=dict(id=123,currentVersionNumber=1,ref=intent['ref'],isPrivate=True,enableGpu=False,enableTpu=False),blob=dict(source=(d/'notebook.ipynb').read_text()))
        snapshot=dict(before=view,after=copy.deepcopy(view),status=dict(status='RUNNING'))
        return d,receipts,snapshot

    def execute_fixture(self,mutate=None,now=1000):
        d,receipts,snapshot=self.fixture()
        if mutate:mutate(receipts,snapshot)
        prepare.save(d/'RECEIPTS_SYNTHETIC.json',receipts);prepare.save(d/'SNAPSHOT_SYNTHETIC.json',snapshot)
        with patch.object(root_actions,'actions',return_value=SimpleNamespace(check=lambda base:None)):
            return root_actions.assemble(d,d/'SNAPSHOT_SYNTHETIC.json',d/'RECEIPTS_SYNTHETIC.json',d/'assembled',now=now)

    def test_late_binding_exact_budget_boundary(self):
        result=self.execute_fixture(now=1360)
        self.assertEqual(result['remaining_seconds'],2040)
        with self.assertRaisesRegex(ValueError,'INSUFFICIENT'):
            self.execute_fixture(now=1360.001)

    def test_source_drift_rejected_before_admission(self):
        with self.assertRaisesRegex(ValueError,'ACTUAL_CPU_PRIVATE_PROVIDER_SOURCE'):
            self.execute_fixture(lambda r,s:s['after']['metadata'].update(currentVersionNumber=2))

    def test_receipt_cap_owner_and_grant_rejected(self):
        for mutate in (lambda r,s:r['storage'].update(output_cap_bytes=512*1024**2+1),
                       lambda r,s:r['resource'].update(owner='unbound'),
                       lambda r,s:r['short_grant'].update(native_authorized=False)):
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):self.execute_fixture(mutate)

if __name__=='__main__':unittest.main(verbosity=2)
