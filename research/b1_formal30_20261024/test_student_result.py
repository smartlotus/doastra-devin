"""Closed-process/partial-result fixtures; no native or model execution."""
from pathlib import Path
import json,tempfile,unittest,tarfile
from types import SimpleNamespace
from unittest.mock import Mock
from .student_result import collect,collect_preserving_unknown,publish,sha,CONTRACT_SHA

ROOT=Path(__file__).resolve().parents[2]


class ResultTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name).resolve();self.owner=dict(pid=123,start_ticks=456,boot_id='fixture')
        self.write('NATIVE_CONTRACT.json',dict(root=941001,model_sha256='model',stats_sha256='stats',checkpoint_sha256='capsule'))
        self.contract=sha(self.base/'NATIVE_CONTRACT.json')
        self.write('STUDENT_BINDING.json',dict(contract_sha256=self.contract,model=dict(model_sha256='model',shared_stats_sha256='stats')))
        self.folder='cold_children/STUDENT_NATIVE/'
        self.write(self.folder+'INTENT.json',dict(argv=[str(self.base/'venv/bin/python'),'-B','-m','research.b1_formal30_20261024.native_worker','--base',str(self.base)]))
        self.write(self.folder+'OWNER.json',self.owner)
        self.write(self.folder+'EXIT.json',dict(child=self.owner,exit_code=2,stdout_closed=True))
        self.write('native/WORKER_RESULT.json',dict(root=941001,optimizer_updates=0,opened=True,
                   status='TECHNICAL_UNKNOWN_NO_REPLAY',error={'type':'TimeoutError'},calls={'unknown':True}))
        self.write('native/OPENED.json',dict(root=941001,contract_sha256=self.contract))

    def write(self,name,value):
        p=self.base/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))

    def test_closed_unknown_is_preserved_never_release(self):
        value=collect(self.base)
        self.assertEqual(value['outcome'],'UNKNOWN_NO_REPLAY');self.assertFalse(value['release_eligible'])
        self.write('native/COMMITTED.json',{'irrelevant':'late failure stays unknown'})
        self.assertEqual(collect(self.base)['outcome'],'UNKNOWN_NO_REPLAY')

    def test_no_exit_or_unresolved_cannot_be_collected(self):
        (self.base/self.folder/'EXIT.json').unlink()
        with self.assertRaises(FileNotFoundError):collect(self.base)
        self.write(self.folder+'EXIT.json',dict(child=self.owner,exit_code=2,stdout_closed=True))
        self.write(self.folder+'UNRESOLVED_CHILD.json',dict(child=self.owner))
        with self.assertRaisesRegex(ValueError,'Unresolved'):collect(self.base)

    def test_qualification_failure_cannot_hide_opened_root(self):
        self.write('native/WORKER_RESULT.json',dict(root=941001,optimizer_updates=0,opened=False,
                   status='QUALIFICATION_FAILED_ROOT_NOT_RUN',error={'type':'ValueError'}))
        with self.assertRaisesRegex(ValueError,'opening'):collect(self.base)
        (self.base/'native/OPENED.json').unlink()
        self.assertEqual(collect(self.base)['outcome'],'NOT_RUN_QUALIFICATION_FAILED')

    def test_wrong_owner_or_base_is_rejected(self):
        self.write(self.folder+'EXIT.json',dict(child=dict(self.owner,pid=999),exit_code=2,stdout_closed=True))
        with self.assertRaisesRegex(ValueError,'closed child'):collect(self.base)
        with self.assertRaisesRegex(ValueError,'closed child'):collect_preserving_unknown(self.base)

    def test_abrupt_closed_exit_without_terminal_keeps_unknown(self):
        (self.base/'native/WORKER_RESULT.json').unlink()
        self.write(self.folder+'EXIT.json',dict(child=self.owner,exit_code=1,stdout_closed=True))
        result=collect_preserving_unknown(self.base)
        self.assertEqual(result['outcome'],'UNKNOWN_NO_REPLAY');self.assertFalse(result['release_eligible'])
        self.assertFalse((self.base/'native/COMMITTED.json').exists())

    def test_unknown_archive_excludes_private_inputs_and_no_republication(self):
        for name in ('TRAINING_RESULT.json','first_inference.EXPORT.json','STUDENT_DISPATCH.json',
                     'STUDENT_DISPATCH_PROVIDER.json','OFFLINE_INPUT_BYTE_RESTORE.json','private/access.json'):
            self.write(name,{'fixture':True})
        objects=Mock()
        def put(path,generation,cap,closeout):
            return dict(file_id='fixture_provider_only',bytes=path.stat().st_size,sha256=sha(path),
                        tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')
        objects.put.side_effect=put
        boundary=SimpleNamespace(base=self.base,inflight=False,closeout_only=False,ensure=Mock(),
                                 controlled=SimpleNamespace(base=self.base,objects=objects))
        value=publish(self.base,boundary)
        self.assertEqual(value['outcome'],'UNKNOWN_NO_REPLAY');self.assertFalse(value['release_eligible'])
        with tarfile.open(self.base/'student_delivery/STUDENT_RESULT.tar') as tf:
            self.assertIn('native/WORKER_RESULT.json',tf.getnames())
            self.assertNotIn('private/access.json',tf.getnames())
        with self.assertRaises(FileExistsError):publish(self.base,boundary)
        self.assertEqual(objects.put.call_count,1)

    def test_closed_policy_failure_is_a_result_not_a_retry(self):
        self.write(self.folder+'EXIT.json',dict(child=self.owner,exit_code=0,stdout_closed=True))
        self.write('native/WORKER_RESULT.json',dict(root=941001,optimizer_updates=0,opened=True,
            status='STUDENT_TRACE_COMMITTED',error=None,calls={'unknown':False},success=False))
        (self.base/'native/trace.npz').write_bytes(b'fixture bytes only; no real array audit claimed')
        row=dict(root=941001,full_success=False,termination='POLICY_FAILURE',accepted_controls=0,
                 engineering_checkpoint=False,model_sha256='model',stats_sha256='stats',checkpoint_sha256='capsule',
                 trace_sha256=sha(self.base/'native/trace.npz'),contract_sha256=self.contract)
        self.write('native/episode.json',row)
        self.write('native/COMMITTED.json',dict(episode_sha256=sha(self.base/'native/episode.json'),trace_sha256=row['trace_sha256']))
        self.write('native/AUDIT.json',dict(status='INDEPENDENT_STUDENT_ARRAY_AND_CALL_AUDIT_PASS',root=941001,
            optimizer_updates=0,full_success=False,accepted_controls=0,termination='POLICY_FAILURE'))
        opening=dict(root=944001,frames=list(range(16)),model_sha256='model',stats_sha256='stats',contract_sha256=CONTRACT_SHA)
        self.write('offline_prefix/OPENED.json',opening);hashes={}
        for i in range(16):
            name='offline_prefix/FRAME_'+str(i).zfill(2)+'_RESULT.json';self.write(name,{'fixture_frame':i});hashes[str(i)]=sha(self.base/name)
        self.write('offline_prefix/RESULT.json',dict(opening,status='OFFLINE_TEACHER_PREFIX16_COMPLETE_NOT_CLOSED_LOOP_EVIDENCE',
            generated_H16_chunks=16,model_queries=16,native_calls=0,optimizer_updates=0,row_sha256=hashes))
        value=collect(self.base)
        self.assertEqual(value['outcome'],'POLICY_FAILURE');self.assertFalse(value['release_eligible'])
        self.write('offline_prefix/FRAME_00_RESULT.json',{'changed':True})
        with self.assertRaisesRegex(ValueError,'row changed'):collect(self.base)


if __name__=='__main__':unittest.main()
