"""Manual controls and live view acceptance without scientific execution."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.smolvla_compact import monitor
from research.smolvla_compact.control_support import verify_manual_state,verify_seal
from research.smolvla_compact.storage import sha

ROOT=Path(__file__).resolve().parents[1]


class ManualControlTests(unittest.TestCase):
    def temp(self):
        path=ROOT/'.runtime/smolvla_manual_tests';path.mkdir(parents=True,exist_ok=True)
        return tempfile.TemporaryDirectory(dir=path)

    def test_launch_and_resume_require_distinct_clean_states(self):
        clean={'status':'PREPARED','pending':None,'session_open':False}
        verify_manual_state(clean,False)
        for status in ('RUNNING','COMPLETE','FAILED','PAUSED'):
            with self.assertRaises(RuntimeError):verify_manual_state({**clean,'status':status},False)
        verify_manual_state({**clean,'status':'PAUSED'},True)
        with self.assertRaises(RuntimeError):verify_manual_state(clean,True)
        with self.assertRaises(RuntimeError):verify_manual_state(clean,False,True)
        for bad in ({'pending':{'step':1}},{'session_open':True}):
            with self.assertRaises(RuntimeError):verify_manual_state({**clean,**bad},False)

    def test_monitor_tracks_changes_without_writing_or_controlling(self):
        with self.temp() as folder:
            run=Path(folder)
            def save(name,value):(run/name).write_text(json.dumps(value),encoding='utf8')
            save('BUDGET.json',{'status':'RUNNING','step':25,'observed_unix':100.,'used':{'optimizer_updates':25,'controls':14},'spent_s':{'training':50.}})
            save('owner.json',{'pid':1,'created':12})
            save('heartbeat.json',{'stage':'training','case_key':'root42','episode_step':14})
            (run/'TRAINING.jsonl').write_text(json.dumps({'loss':.5,'grad_norm_before_clip':2.,'lr':.0001})+'\n',encoding='utf8')
            before={p.name:p.read_bytes() for p in run.iterdir()}
            a=monitor.snapshot(run,now=130.,alive=lambda t:True)
            self.assertEqual(a['updates'],25);self.assertEqual(a['training_eta_to_250_s'],450.)
            self.assertEqual(a['heartbeat_age_s'],30.);self.assertIn('0.5',monitor.render(a))
            self.assertEqual(before,{p.name:p.read_bytes() for p in run.iterdir()})
            save('BUDGET.json',{'status':'RUNNING','step':50,'observed_unix':150.,'used':{},'spent_s':{'training':90.}})
            self.assertEqual(monitor.snapshot(run,now=151.,alive=lambda t:True)['updates'],50)
            (run/'STOP').write_text('{}')
            self.assertEqual(monitor.snapshot(run,alive=lambda t:True)['status'],'PAUSE_REQUESTED_WAIT_SAFE_BOUNDARY')

    def test_monitor_stale_or_missing_owner_is_observation_only(self):
        with self.temp() as folder:
            run=Path(folder);(run/'BUDGET.json').write_text(json.dumps({'status':'RUNNING','observed_unix':1,'used':{},'step':0}))
            state=monitor.snapshot(run,now=1000,alive=lambda t:False)
            self.assertEqual(state['status'],'OWNER_MISSING_CHECK_LOG');self.assertTrue(state['heartbeat_stale'])
            self.assertEqual(json.loads((run/'BUDGET.json').read_text())['status'],'RUNNING')

    def test_monitor_handles_missing_and_malformed_snapshots(self):
        with self.temp() as folder:
            run=Path(folder);self.assertEqual(monitor.snapshot(run)['status'],'NOT_PREPARED')
            (run/'BUDGET.json').write_text('{partial')
            self.assertTrue(monitor.snapshot(run)['read_errors'])

    def test_monitor_distinguishes_starting_from_verified_startup_refusal(self):
        with self.temp() as folder:
            base=Path(folder);run=base/'runs/run1';run.mkdir(parents=True)
            transport=base/'.runtime/run1';transport.mkdir(parents=True)
            (run/'BUDGET.json').write_text(json.dumps({'status':'PREPARED','step':0,'used':{}}))
            (transport/'launch_dispatch.json').write_text(json.dumps({'pid':88,'created':1,'log':str(transport/'launch.log')}))
            self.assertEqual(monitor.snapshot(run,alive=lambda t:bool(t and t.get('pid')==88))['status'],'STARTING_WAIT_WORKER_ACK')
            (transport/'launch_exit.json').write_text(json.dumps({'returncode':1}))
            view=monitor.snapshot(run,alive=lambda t:False)
            self.assertEqual(view['status'],'STARTUP_REFUSED_SEE_LOG')
            self.assertIn('launch.log',monitor.render(view))

    def test_f_r_p_and_arrow_scan_codes_never_control_run(self):
        for key in ('f','F','r','R','p','P'):
            self.assertEqual(monitor.key_action(key),'ignore')
        self.assertEqual(monitor.key_action('\xe0','P'),'ignore')
        self.assertEqual(monitor.key_action('\x00','Q'),'ignore')
        for key in ('q','Q','\x1b'):self.assertEqual(monitor.key_action(key),'close')

    def test_seal_accepts_only_explicit_additive_revision(self):
        with self.temp() as folder:
            plan=Path(folder);source=plan/'source.py';source.write_text('old')
            (plan/'SOURCE_FREEZE.json').write_text(json.dumps({str(source):sha(source)}))
            verify_seal(plan);old=sha(source);source.write_text('new')
            with self.assertRaises(FileNotFoundError):verify_seal(plan)
            revision={'pass':True,'parent_seal_sha256':sha(plan/'SOURCE_FREEZE.json'),
                      'superseded_files_sha256':{str(source):old},'bound_files_sha256':{str(source):sha(source)}}
            (plan/'MANUAL_CONTROL_REVISION.json').write_text(json.dumps(revision))
            verify_seal(plan);source.write_text('unexpected')
            with self.assertRaises(RuntimeError):verify_seal(plan)


if __name__=='__main__':unittest.main()
