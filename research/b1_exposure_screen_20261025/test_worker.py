import tempfile
import json
from pathlib import Path
import unittest
from .worker import _drive, aggregate, decide, execute


ANCHORS=[{'episode_id':'e','frame':i,'group':g} for i,g in enumerate(('lateral','retained'))]


class FakeBackend:
    def __init__(self,output,stop=False): self.output=output; self.stop=stop; self.steps=0
    def restore_initial(self,arm): self.steps=0; return {'model':'same','optimizer':'same','rng':'same'}
    def predict_raw(self,anchor): return [0.,0.,0.,0.],[1.,0.,0.,0.]
    def update(self,windows):
        self.steps+=1
        if self.stop: (self.output/'STOP').touch()
        return .5
    def save(self,path): Path(path).write_text('FIXTURE_NOT_MODEL')
    def close(self): pass


class WorkerTests(unittest.TestCase):
    def schedule(self):
        return {'updates_per_arm':2,'batch_size':1,'anchors':ANCHORS,'uniform':[{},{}],'mixed':[{},{}]}
    def test_complete_and_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'; backend=FakeBackend(out)
            result=_drive(self.schedule(),out,backend,seconds=10,clock=lambda:0.)
            self.assertEqual(result['updates'],{'uniform':2,'mixed':2})
            self.assertEqual(result['prediction_returns'],6)
            with self.assertRaises(FileExistsError): _drive(self.schedule(),out,backend,seconds=10,clock=lambda:0.)
    def test_stop_saves_partial_and_never_starts_second_arm(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            with self.assertRaises(InterruptedError):
                _drive(self.schedule(),out,FakeBackend(out,stop=True),seconds=10,clock=lambda:0.)
            r=json.loads((out/'TERMINAL.json').read_text())
            self.assertTrue(r['partial_saved']);self.assertEqual(r['updates'],{'uniform':1,'mixed':0})
            self.assertEqual(r['policy_restore_attempts'],1)
    def test_wrong_formal_schedule_rejected_before_directory(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'scope.json';p.write_text('{}');out=Path(d)/'run'
            with self.assertRaises(ValueError):execute(p,out,None)
            self.assertFalse(out.exists())
    def test_expired_budget_prevents_policy_restore(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'; ticks=iter((0.,11.,12.))
            with self.assertRaises(TimeoutError):
                _drive(self.schedule(),out,FakeBackend(out),seconds=10,clock=lambda:next(ticks))
            r=json.loads((out/'TERMINAL.json').read_text())
            self.assertEqual(r['policy_restore_attempts'],0)
            self.assertEqual(r['update_attempts'],0)
    def test_save_failure_is_recorded_not_claimed_as_recovery(self):
        class BrokenSave(FakeBackend):
            def save(self,path): raise OSError('fixture disk failure')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            with self.assertRaises(InterruptedError):
                _drive(self.schedule(),out,BrokenSave(out,stop=True),seconds=10,clock=lambda:0.)
            r=json.loads((out/'TERMINAL.json').read_text())
            self.assertFalse(r['partial_saved'])
            self.assertEqual(r['save_error_type'],'OSError')
    def test_retention_failure_blocks_fit_signal(self):
        c={'lateral':[1,0,0,0],'retained':[.1]*4}
        t={'lateral':[.5,0,0,0],'retained':[.1,.1,.12,.1]}
        self.assertEqual(decide(c,t)['decision'],'STOP_EXACT_SCREEN')
    def test_metrics_weight_episodes_equally(self):
        anchors=ANCHORS+[{'episode_id':'f','frame':i,'group':g} for i,g in enumerate(('lateral','lateral','retained'))]
        rows=[{**a,'prediction':[0.]*4,'target':[1. if a['episode_id']=='e' else 0.]*4} for a in anchors]
        self.assertEqual(aggregate(rows,anchors)['lateral'],[.5]*4)
        with self.assertRaises(ValueError): aggregate(rows[:-1],anchors)


if __name__ == '__main__':unittest.main()
