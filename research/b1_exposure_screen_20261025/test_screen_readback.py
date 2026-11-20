"""Synthetic evidence tests; never constructs a model or loads training arrays."""
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from .screen_readback import audit,same_metrics
from .worker import aggregate,decide

class ScreenReadbackTests(unittest.TestCase):
    def test_roundoff_only_not_material_metric_change(self):
        self.assertTrue(same_metrics({'x':[.5]},{'x':[.5+5e-16]}))
        self.assertFalse(same_metrics({'x':[.5]},{'x':[.5+1e-8]}))
        self.assertFalse(same_metrics({'x':[.5]},{'x':[float('nan')]}))
    def test_full_journal_then_missing_update_is_rejected(self):
        schedule=Path('.runtime/b1_exposure_screen_20261025/SCHEDULE.json')
        anchors=json.loads(schedule.read_bytes())['anchors']
        targets={(a['episode_id'],a['frame']):[1.]*4 for a in anchors}
        docs={'CHILD_EXIT.json':{'returncode':0,'timed_out':False,'forced_kill':False},
              'SUPERVISOR_INTENT.json':{'seconds':1800,'shutdown_grace':30,'automatic_replay':False},
              'result/uniform_INITIAL.json':{'model':'fixture'},'result/mixed_INITIAL.json':{'model':'fixture'}}
        metrics={};events=[]
        for label in ('baseline','uniform','mixed'):
            rows=[dict(a,prediction=[.9]*4,target=[1.]*4) for a in anchors]
            for i,row in enumerate(rows):docs[f'result/{label}_{i:04d}.json']=row
            metrics[label]=aggregate(rows,anchors);docs['result/'+label+'_METRICS.json']=metrics[label]
        for arm in ('uniform','mixed'):
            events.append({'event':'RESTORE_STARTED','arm':arm})
            if arm=='uniform':events.extend({'event':'PREDICTION_STARTED','label':'baseline','index':i} for i in range(908))
            for step in range(1,1001):
                events.extend({'event':kind,'arm':arm,'step':step,'loss':.1} for kind in ('UPDATE_STARTED','UPDATE_RETURNED'))
            events.extend({'event':'PREDICTION_STARTED','label':arm,'index':i} for i in range(908))
        docs['result/TERMINAL.json']={'status':'COMPLETE_TRAINING_FIT_SCREEN_ONLY','updates':{'uniform':1000,'mixed':1000},
             'update_attempts':2000,'prediction_attempts':2724,'prediction_returns':2724,'policy_restore_attempts':2,
             'automatic_replay':False,'metrics':metrics,'decision':decide(metrics['uniform'],metrics['mixed'])}
        members={'result/uniform_FINAL.pt':'fixture','result/mixed_FINAL.pt':'fixture'}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'ARCHIVE.json').write_text('{"sha256":"fixture"}')
            def save(rows):
                raw=('\n'.join(json.dumps(r) for r in rows)+'\n').encode()
                with tarfile.open(root/'RESULTS.tar','w') as archive:
                    member=tarfile.TarInfo('result/EVENTS.jsonl');member.size=len(raw);archive.addfile(member,io.BytesIO(raw))
            save(events)
            with patch('research.b1_exposure_screen_20261025.screen_readback.read_archive',return_value=(members,docs)):
                self.assertEqual(audit(root,schedule,targets)['status'],'COMPLETE_TRAINING_FIT_SCREEN_ONLY')
                save(events[:909]+events[910:])
                with self.assertRaisesRegex(ValueError,'journal'):audit(root,schedule,targets)
                save(events);bad=dict(targets);bad[next(iter(bad))]=[0.]*4
                with self.assertRaisesRegex(ValueError,'target'):audit(root,schedule,bad)

if __name__=='__main__':unittest.main()
