import base64
import copy
import json
from pathlib import Path
import tempfile
import unittest
from research.pusht_formal_act_20261024 import resume_bundle as r


def fixture():
    base='/content/formal_act_original';context=dict(task_id='fixture',endpoint='old',notebook_uuid='original',source_packet_sha256='source')
    payload=dict(schema='formal-act.clean-resume.v1',original_base=base,origin_notebook_uuid='original',original_context=context,
        original_final=dict(context,status='PAUSED_SAFE_BOUNDARY',all_training_children_closed=True,release_eligible=True,
            uncommitted_compute_unknown=False,persistence_unknown_status_paths=[],proven_formal_updates=123,proven_engineering_updates=3),
        original_release=dict(status='RELEASE_CONFIRMED',endpoint='old'),files={})
    def put(name,value):
        raw=json.dumps(value).encode();payload['files'][name]=dict(data=base64.b64encode(raw).decode(),bytes=len(raw),sha256=r.digest(raw))
    def cp(model,step):
        stem='g_'+str(step)+'_abcd.COMMITTED';name='runs/'+model+'/checkpoints/'+stem+'.json'
        local=dict(status='COMMITTED',identity=model,step=step,sha256='fixture-tensor',bytes=10)
        put(name,local)
        put('runs/'+model+'/provider/'+stem+'.PROVIDER.json',dict(status='PROVIDER_COMMITTED_READBACK_PASS',identity=model,
            step=step,checkpoint_sha256=local['sha256'],checkpoint_bytes=10,local_receipt_sha256=payload['files'][name]['sha256']))
        return base+'/'+name
    put('runs/qualification/RUN.json',dict(identity='qualification'))
    zero=cp('qualification',0);second=cp('qualification',2)
    put('runs/qualification/QUALIFICATION.json',dict(status='PASS',actual_optimizer_updates=3,formal_optimizer_updates=0,
        zero_receipt=zero,reference_receipt=second,replay_receipt=second))
    put('runs/24_7101/RUN.json',dict(identity='24_7101'))
    receipt=cp('24_7101',123);put('runs/24_7101/STATUS.json',dict(event='PAUSED',step=123,receipt=receipt))
    return payload,put


class ResumeTests(unittest.TestCase):
    def test_failed_restore_preserves_previously_committed_lower_bound(self):
        from research.pusht_formal_act_20261024.cloud_job import counts
        from research.pusht_formal_act_20261024.portable_unit.manifest import atomic
        root=Path(__file__).resolve().parents[3]/'.runtime/formal_act_20261024_tests';root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            base=Path(directory)
            atomic(base/'RESUME_IMPORT_INTENT.json',dict(decisions=[dict(model='24_7101',mode='resume',step=2500)]))
            atomic(base/'runs/24_7101/STATUS.json',dict(event='FAILED',step=0))
            result=counts(base)
            self.assertEqual(result['proven_formal_updates'],2500)
            self.assertEqual(result['proven_engineering_updates'],3)
            self.assertTrue(result['uncommitted_compute_unknown'])

    def test_clean_pause_preserves_updates_and_registered_order(self):
        payload,_=fixture();files,decisions=r.inspect(payload)
        self.assertEqual([v['mode'] for v in decisions],['resume','train','train','train'])
        self.assertEqual(decisions[0]['step'],123)
        self.assertEqual(decisions[0]['checkpoint'],'/content/formal_act_original/runs/24_7101/checkpoints/g_123_abcd.COMMITTED.json')

    def test_unknown_outcome_or_live_original_is_not_restartable(self):
        payload,_=fixture();payload['original_final']['uncommitted_compute_unknown']=True
        with self.assertRaises(ValueError):r.inspect(payload)
        payload,_=fixture();payload['original_release']['status']='RELEASE_UNKNOWN'
        with self.assertRaises(ValueError):r.inspect(payload)

    def test_cannot_import_stop_or_change_provider_identity(self):
        payload,put=fixture();put('runs/24_7101/STOP',{})
        with self.assertRaises(ValueError):r.inspect(payload)
        payload,put=fixture();name='runs/24_7101/provider/g_123_abcd.COMMITTED.PROVIDER.json'
        value=json.loads(base64.b64decode(payload['files'][name]['data']));value['step']=124;put(name,value)
        with self.assertRaises(ValueError):r.inspect(payload)

    def test_actual_bounded_chunks_roundtrip_and_no_overwrite(self):
        root=Path(__file__).resolve().parents[3]/'.runtime/formal_act_20261024_tests';root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            base=Path(directory);source=base/'resume.json';source.write_bytes(json.dumps(fixture()[0]).encode())
            parts=r.chunks(source,base/'parts');r.assemble(base/'parts',parts['sha256'])
            self.assertEqual(source.read_bytes(),(base/'parts/RESUME_BUNDLE.json').read_bytes())
            with self.assertRaises(FileExistsError):r.assemble(base/'parts',parts['sha256'])


if __name__=='__main__':unittest.main()
