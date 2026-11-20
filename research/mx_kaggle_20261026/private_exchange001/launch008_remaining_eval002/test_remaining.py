import hashlib
import json
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import patch
from . import remaining as r
from . import runtime

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'.runtime/mx_formal_v1/private/launch005/0a3bd903377247abb1376a0ea8309f4e/terminal_output_1793016840905191300'
PACKET=ROOT/'research/mx_kaggle_20261026/private_exchange001/launch008_prefix_fix/source/packet010.tar.bin'

class RecoveryTests(unittest.TestCase):
    def test_real_metadata_stage_with_fixture_capsules(self):
        # Tiny injected capsule bytes test staging only, never claim real model acceptance.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            base=Path(tmp);c0=base/'c0';c1=base/'c1';c0.write_bytes(b'fixture0');c1.write_bytes(b'fixture1')
            caps={a:(r.sha(p),p.stat().st_size) for a,p in [('C0',c0),('C1',c1)]}
            args=dict(evidence=BASE/'sparse_read001',terminal=BASE/'MX_FINAL.json',packet=PACKET,
                      c0=c0,c1=c1,output=base/'new',endpoint='fixture/prospective@new-nonce')
            before=r.sha(BASE/'sparse_read001/PARTIAL_READBACK.json')
            with patch.object(r,'CAPSULES',caps):result=r.prepare(**args)
            stage=r.read(base/'new/STAGED.json')
            self.assertEqual(result['remaining_units'],22)
            self.assertEqual(stage['new_updates'],0)
            self.assertEqual(stage['remaining_eval_budget']['live_controls'],22901)
            self.assertEqual(stage['remaining_eval_budget']['live_physics'],1145050)
            self.assertEqual(stage['remaining_eval_budget']['renders'],45846)
            self.assertEqual(len(list((base/'new').rglob('*.pt'))),2)
            self.assertEqual(len(list((base/'new/training').glob('*/STEP_*.json'))),500)
            self.assertEqual(r.sha(base/'new/evaluation/native_ledger/NATIVE_BUDGET.json'),r.sha(BASE/'sparse_read001/evidence/run/evaluation/native_ledger/NATIVE_BUDGET.json'))
            self.assertEqual(r.read(base/'new/origin008/IDENTITY.json')['endpoint'],r.OLD_ENDPOINT)
            self.assertEqual(r.sha(BASE/'sparse_read001/PARTIAL_READBACK.json'),before)
            with self.assertRaises(ValueError):r.prepare(**args)
            # STOP is checked before any scientific module import or invocation.
            (base/'new/STOP').write_text('fixture stop')
            cfg=dict(run_root=str(base/'new'),resume=True,endpoint=args['endpoint'],contract_sha256=r.CONTRACT)
            r.write(base/'job.json',cfg)
            with self.assertRaisesRegex(ValueError,'Stopped'):
                r.execute(base/'job.json',r.sha(base/'job.json'),result['stage_sha256'])
            with patch.object(r,'CAPSULES',caps):runtime.archive_run(base/'new',base/'archive.tar',0)
            with tarfile.open(base/'archive.tar') as archive:
                names=archive.getnames()
                self.assertFalse(any(n.endswith('.pt') for n in names))
                self.assertIn('run/CHECKPOINT_EXTERNAL_REFS.json',names)
                self.assertEqual(sum('/STEP_' in n for n in names),500)
            self.assertTrue((base/'new/training/C0/step0250.pt').exists())

    def test_closed_endpoint_rejected_before_input_reads(self):
        with self.assertRaisesRegex(ValueError,'fresh'):
            r.prepare('absent','absent','absent','absent','absent',Path(__file__).parent/'nonexistent',r.OLD_ENDPOINT)

    def test_pending_or_overspent_native_budget_rejected(self):
        for value in [dict(pending={},caps={'x':2},charged={'x':1}),dict(pending=None,caps={'x':2},charged={'x':3})]:
            with self.assertRaises(ValueError):r.remaining_budget(value)

    def test_modified_capsule_refused(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            p=Path(tmp)/'bad';p.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'Pinned input'):
                r.prepare(BASE/'sparse_read001',BASE/'MX_FINAL.json',PACKET,p,p,Path(tmp)/'new','fixture/new@nonce')
            self.assertFalse((Path(tmp)/'new').exists())

    def test_original_supervisor_routes_only_new_worker_and_restores(self):
        original_process=runtime.original.subprocess;calls=[]
        def supervisor(*args):
            runtime.original.subprocess.Popen(['python','-B','-m','research.mx_kaggle_20261026.private_exchange001.runtime','worker','--config','bound'],cwd='fixed')
            return {'fixture':True}
        with patch.object(runtime,'validate',return_value=({},{})),patch.object(runtime.original,'supervise',side_effect=supervisor),patch.object(original_process,'Popen',side_effect=lambda argv,**kw:calls.append((argv,kw))):
            self.assertEqual(runtime.supervise('config','sha'),{'fixture':True})
        self.assertIs(runtime.original.subprocess,original_process)
        self.assertEqual(calls[0][0][3],runtime.PACKAGE+'.runtime')
        self.assertEqual(calls[0][1],{'cwd':'fixed'})

    def test_runtime_budget_cannot_exceed_original_provider_envelope(self):
        cfg=dict(remaining_eval_revision=dict(runtime_sha256=r.sha(runtime.__file__),remaining_sha256=r.sha(r.__file__),restore=dict.fromkeys(['evidence','terminal','packet','c0','c1'],'fixture')),
                 wall_seconds=4801,publication_seconds=600,stop_grace_seconds=600,endpoint='new@nonce')
        with patch.object(runtime.original,'validate',return_value=(cfg,{})):
            with self.assertRaisesRegex(ValueError,'4800'):runtime.validate('config','sha')

    def test_capsule_get_uses_pinned_ids_hashes_and_closes_inflight(self):
        class Boundary:
            inflight=False
            def ensure(self):assert not self.inflight
        boundary=Boundary();calls=[]
        class API:
            def verify_bytes(self,file_id,digest,size,sink):
                calls.append(file_id);sink.write(b'fixture');return 7
        caps=dict.fromkeys(['C0','C1'],(hashlib.sha256(b'fixture').hexdigest(),7))
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp,patch.object(r,'CAPSULES',caps):
            result=r.hydrate_capsules(API,boundary,Path(tmp)/'inputs')
            self.assertEqual(set(result),{'c0','c1'})
            self.assertEqual(calls,[r.CAPSULE_IDS['C0'],r.CAPSULE_IDS['C1']])
            self.assertFalse(boundary.inflight)

if __name__=='__main__':unittest.main()
