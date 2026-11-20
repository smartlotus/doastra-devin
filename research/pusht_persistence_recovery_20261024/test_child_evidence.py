import json
from pathlib import Path
import tempfile
import unittest
from .child_evidence import ORDER,audit
from .recovery_bundle import prepare,materialize,allowed


class ChildEvidenceTests(unittest.TestCase):
    def setUp(self):
        folder=Path(__file__).resolve().parents[2]/'.runtime/persistence_recovery_tests';folder.mkdir(parents=True,exist_ok=True)
        temp=tempfile.TemporaryDirectory(dir=folder);self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        self.base=self.root/'base';self.base.mkdir()
        self.final=dict(status='FOUR_FORMAL_MODELS_PROVIDER_VERIFIED',remote_boot_id='new-boot')
        self.put('FINAL.json',self.final);self.put('JOB_EXIT.json',{})
        for index,name in enumerate(ORDER):
            model,mode=name.rsplit('_',1);owner=dict(pid=index+1,start_ticks=index+10,boot_id='new-boot')
            argv=['python','/packet/recovery/recovery_worker.py','--run','/content/runs/'+model]
            argv+=['--import-sha256','fixture'] if mode=='recover-vm-loss' else ['--mode',mode]
            self.put('children/'+name+'/INTENT.json',dict(argv=argv))
            self.put('children/'+name+'/OWNER.json',owner)
            self.put('children/'+name+'/EXIT.json',dict(child=owner,exit_code=0,stdout_closed=True))

    def put(self,name,value):
        p=self.base/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value),encoding='utf8')

    def test_actual_child_records_survive_bounded_return_and_reaudit(self):
        original=audit(self.base,self.final)
        context=dict(task_id='fixture',endpoint='fixture',notebook_uuid='fixture',source_packet_sha256='fixture')
        parts=self.root/'parts';prepare(self.base,parts,context)
        returned=self.root/'returned';materialize(parts,returned,context)
        self.assertEqual(audit(returned,self.final),original)
        self.assertFalse(allowed('children/unknown/OWNER.json'))
        self.assertFalse(allowed('private/access.json'))

    def test_missing_exit_or_modified_identity_refuses_release(self):
        p=self.base/'children'/ORDER[-1]/'EXIT.json';data=p.read_bytes();p.unlink()
        with self.assertRaises(FileNotFoundError):audit(self.base,self.final)
        value=json.loads(data);value['child']['boot_id']='old-boot';p.write_text(json.dumps(value),encoding='utf8')
        with self.assertRaises(ValueError):audit(self.base,self.final)
