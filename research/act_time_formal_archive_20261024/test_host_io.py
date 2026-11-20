import json
import tempfile
import unittest
from pathlib import Path
from .host_io import observe,dispatch


class ObservationTests(unittest.TestCase):
    def test_transient_final_get_after_exit_collects_without_redispatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/'run';private=root/'private';run.mkdir();private.mkdir()
            execution={'endpoint':'fixture'};rounds=[0]
            available={'OUTER_CHILD.json':dict(execution=execution,child={'pid':1}),
                'OUTER_EXIT.json':dict(execution=execution,child={'pid':1},exit_code=0),
                'CLOUD_FINAL.json':{'status':'fixture'},'WORKER_EXIT.json':{'exit_code':0}}
            class Client:
                def download(self,source,target):
                    name=source.rsplit('/',1)[-1]
                    if name not in available or name=='CLOUD_FINAL.json' and rounds[0]==0:raise FileNotFoundError(name)
                    Path(target).write_text(json.dumps(available[name]))
            def wait(seconds):rounds[0]+=1
            ticks=[]
            def tick(n):
                if rounds[0]>0:raise AssertionError('Terminal collection must be GET-only')
                ticks.append(n)
            observe(Client(),tick,'/content/fixture',execution,run,private,wait)
            self.assertEqual(rounds[0],1);self.assertTrue((run/'CLOUD_FINAL.json').exists())
            self.assertEqual(ticks,[1]);self.assertFalse((run/'ACCESS_SERVICE_FAILED.json').exists())
            self.assertTrue((run/'WORKER_EXIT.original.json').exists())

    def test_ambiguous_dispatch_cannot_be_repeated(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/'run';private=root/'private';run.mkdir();private.mkdir();calls=[]
            class Runtime:
                def execute_code(self,*args,**kwargs):calls.append(1);raise TimeoutError('response lost')
            dispatch(Runtime(),'/content/fixture',{},run,private)
            with self.assertRaises(FileExistsError):dispatch(Runtime(),'/content/fixture',{},run,private)
            self.assertEqual(len(calls),1);self.assertTrue((run/'DISPATCH_RETURN_UNKNOWN.json').exists())
