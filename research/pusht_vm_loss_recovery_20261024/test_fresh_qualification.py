import json
from pathlib import Path
import tempfile
import unittest
from .fresh_qualification import verify_fresh


class FreshQualificationTests(unittest.TestCase):
    def setUp(self):
        directory=Path(__file__).resolve().parents[2]/'.runtime/vm_loss_tests';directory.mkdir(parents=True,exist_ok=True)
        temp=tempfile.TemporaryDirectory(dir=directory);self.addCleanup(temp.cleanup);self.base=Path(temp.name)
        self.q=self.base/'runs/qualification/QUALIFICATION.json'
        self.write(self.base/'JOB_CONFIG.json',{'endpoint':'fresh-endpoint'})
        for index,mode in enumerate(('qualify-start','qualify-resume')):
            folder=self.base/'children'/('qualification_'+mode)
            owner=dict(pid=100+index,start_ticks=200+index,boot_id='fresh-boot')
            self.write(folder/'OWNER.json',owner)
            self.write(folder/'INTENT.json',dict(argv=['python','--run',str(self.q.parent),'--mode',mode]))
            self.write(folder/'EXIT.json',dict(child=owner,exit_code=0,stdout_closed=True))

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf8')

    def test_two_closed_current_boot_processes(self):
        result=verify_fresh(self.base,self.q,'fresh-endpoint','fresh-boot')
        self.assertEqual(len(result['children']),2)

    def test_old_boot_or_old_endpoint_rejected(self):
        for endpoint,boot in [('old-endpoint','fresh-boot'),('fresh-endpoint','old-boot')]:
            with self.assertRaises(ValueError):verify_fresh(self.base,self.q,endpoint,boot)

    def test_missing_exit_does_not_count_as_qualification(self):
        (self.base/'children/qualification_qualify-resume/EXIT.json').unlink()
        with self.assertRaises(FileNotFoundError):verify_fresh(self.base,self.q,'fresh-endpoint','fresh-boot')
