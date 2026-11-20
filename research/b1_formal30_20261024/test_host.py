import copy,unittest,tempfile,json,io,tarfile
from pathlib import Path
from .host import accept,validate_archive,accept_failure

ROOT=Path(__file__).resolve().parents[2]


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.context=dict(task_id='task',endpoint='endpoint',notebook_uuid='uuid')
        self.owner=dict(pid=10,start_ticks=100,boot_id='boot');self.started=dict(self.owner,process_group=10)
        self.ended=dict(child=self.owner,exit_code=0,stdout_closed=True)
        ref=dict(line='b1',parent_id='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh',tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='fixture',bytes=100)
        self.student=dict(status='STUDENT_EVIDENCE_PROVIDER_VERIFIED',root=941001,outcome='UNKNOWN_NO_REPLAY',provider=ref,release_eligible=False)
        self.final=dict(self.context,status='B1_STUDENT_PROVIDER_SAVED_GROUP_CLOSED',child_exit=self.ended,
            child_tree=dict(original_child=self.owner,process_group=10,members=[],status='EXACT_CHILD_PROCESS_GROUP_EMPTY'),
            actual_formal_updates=10000,qualification_updates=3,student_delivery=self.student)

    def test_closed_unknown_can_be_saved_without_scientific_success(self):
        self.assertEqual(accept(self.final,self.started,self.ended,self.context),self.student['provider'])
        self.assertEqual(self.final['student_delivery']['outcome'],'UNKNOWN_NO_REPLAY')

    def test_live_group_and_partial_training_rejected(self):
        for key,value in [('members',[{'pid':11}]),('original_child',dict(self.owner,boot_id='another'))]:
            bad=copy.deepcopy(self.final);bad['child_tree'][key]=value
            with self.assertRaises(ValueError):accept(bad,self.started,self.ended,self.context)
        bad=copy.deepcopy(self.final);bad['actual_formal_updates']=9999
        with self.assertRaises(ValueError):accept(bad,self.started,self.ended,self.context)

    def test_failure_release_preserves_incomplete_and_requires_closure(self):
        final=copy.deepcopy(self.final);ended=dict(self.ended,exit_code=1)
        final.update(status='B1_CLOSED_INCOMPLETE_EVIDENCE',child_exit=ended,actual_formal_updates='UNKNOWN')
        final['failure_delivery']=dict(self.context,status='CLOSED_FAILURE_OUTPUTS_PROVIDER_SAVED',
            child_exit=ended,child_tree=final['child_tree'],provider=self.student['provider'])
        self.assertEqual(accept_failure(final,self.started,ended,self.context),self.student['provider'])
        with self.assertRaises(ValueError):accept(final,self.started,ended,self.context)
        final['child_tree']['members']=[{'pid':11}]
        with self.assertRaises(ValueError):accept_failure(final,self.started,ended,self.context)

    def test_archive_must_match_actual_final_even_with_valid_transport_hash(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as directory:
            path=Path(directory)/'result.tar'
            row={k:v for k,v in self.student.items() if k not in ('status','provider')};row['status']='CLOSED_STUDENT_EVIDENCE_NOT_YET_PROVIDER_VERIFIED'
            data=json.dumps(row).encode()
            with tarfile.open(path,'w') as tf:
                member=tarfile.TarInfo('student_delivery/RESULT.json');member.size=len(data);tf.addfile(member,io.BytesIO(data))
            self.assertTrue(validate_archive(path,self.student))
            other=dict(self.student,outcome='SUCCESS')
            with self.assertRaisesRegex(ValueError,'differs'):validate_archive(path,other)


if __name__=='__main__':unittest.main()
