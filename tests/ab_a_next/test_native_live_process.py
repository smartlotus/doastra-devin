"""Two real OS processes exercise native live orchestration with synthetic records."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'research/ab_a_next'
sys.path.insert(0, str(SOURCE))
import native_live_cloud as cloud
import native_live_worker as worker
from qualification_process import read, spawn


FAKE_EXECUTE = '''
def fixture_rows(first,last,query=False,terminal=True):
    rows=[dict(kind='control',control=n,action=[.1,.2],observation_sha256='1'*64,
        integration_sha256='2'*64,terminated=False,truncated=False,
        truth=dict(before=dict(x=n),after=dict(x=n+1))) for n in range(first,last)]
    if query:
        rows.append(dict(kind='query',nonce=123,feature_sha256='3'*64,
            raw_model_input_sha256='4'*64,observation_sha256='5'*64,
            plan=dict(queried_at=13,available_at=13,actions=[[.1,.2]]*6,
                      plan_id='original-plan',source_id='fte6101')))
    if terminal:
        rows.append(dict(kind='terminal',status='PAUSED' if last==13 else 'QUALIFICATION_PREFIX_COMPLETE',
            pending_budget_operation=None,policy_rng_sha256='6'*64,ambient_rng_sha256='7'*64))
    return rows

def execute(payload,process_directory):
    import gzip
    from types import SimpleNamespace
    controller=LiveController(payload,process_directory);controller.preflight()
    case=Path(payload['case_directory']);spec=payload['spec'];first=payload['stage']=='start'
    counts={k:v for k,v in LIMITS.items() if k!='initial_controls'}
    if first:
        counts.update(controls=6,physics_steps=300,renders=7,restores=1,branch_controls=6)
    budget=SimpleNamespace(counts=counts,value=dict(pending=None))
    def save_budget():
        path=Path(payload['budget_directory'])/'BUDGET.json'
        temporary=path.with_suffix('.fixture')
        temporary.write_text(json.dumps(dict(run_id=spec['run_id'],binding=spec['binding'],
            counts=counts,pending=None)))
        temporary.replace(path)
    save_budget()
    receipt=None
    if first:
        assert controller.stopped(spec['run_id'],control=13,budget=budget)
        path=case/'CHECKPOINT.json'
        publish(path,dict(run_id=spec['run_id'],binding=spec['binding'],committed_controls=6,
            next_absolute_control=13,next_query_control=19,plan_offset=0,
            active_plan=dict(queried_at=13),budget_counts=counts))
        receipt=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
    else:
        assert not controller.stopped(spec['run_id'],control=13,budget=budget)
    journal=case/('start.jsonl.gz' if first else 'resume.jsonl.gz')
    with gzip.open(journal,'wt',encoding='utf-8') as stream:
        for row in fixture_rows(7 if first else 13,13 if first else 19,query=first):
            stream.write(json.dumps(row)+'\\n')
    return dict(terminal=dict(status='PAUSED' if first else 'QUALIFICATION_PREFIX_COMPLETE'),
        checkpoint_receipt=receipt,budget_counts=counts,
        journal=dict(path=str(journal),bytes=journal.stat().st_size,sha256=sha(journal)))
'''


class Reply:
    def __init__(self, value): self.value = value
    def __enter__(self): return self
    def __exit__(self, *_): return False
    def json(self): return self.value


class LiveProcessTests(unittest.TestCase):
    def test_live_stop_is_acknowledged_after_exit_and_resume_uses_a_different_os_process(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.ops/local') as directory:
            root=Path(directory);source=root/'source';source.mkdir()
            for name in ('qualification_process.py','native_qualification_worker.py'):
                shutil.copyfile(SOURCE/name,source/name)
            prefix=(SOURCE/'native_live_worker.py').read_text(encoding='utf-8').split('\ndef execute(')[0]
            (source/'native_live_worker.py').write_text(prefix+FAKE_EXECUTE,encoding='utf-8')
            namespace={};exec(prefix+FAKE_EXECUTE,namespace)
            rows=namespace['fixture_rows'](7,13,query=True,terminal=False)+namespace['fixture_rows'](13,19)
            evidence=root/'evidence';evidence.mkdir()
            spec=dict(run_id='native-live-process-fixture',binding='b'*64,trial='a'*32,
                mode='A2_NATIVE_QUALIFICATION',limits=dict(worker.LIMITS),qualification_controls_per_branch=12,
                qualification_end_control=19,deadline_monotonic=time.monotonic()+30,
                stop_root=str(root/'global'),folder_id='folder-original',request_id='request-original',
                proof_id='proof-original',live_control=dict(profile=worker.PROFILE,trial='a'*32,wait_seconds=10))
            class Drive:
                def __init__(self):
                    self.messages={role:cloud.request_value(spec,'WAIT') for role in ('request','proof')}
                    self.pause_saw_clean_exit=False
                def request(self,method,url,**options):
                    role='request' if url.endswith(spec['request_id']) else 'proof'
                    if method=='PATCH':
                        value=json.loads(options['json']['description']);self.messages[role]=value
                        if value['command']=='ARMED':
                            self.messages['request']=cloud.request_value(spec,'STOP')
                        elif value['command']=='PAUSED':
                            returned=read(evidence/'workers/start/RETURN.json')
                            self.pause_saw_clean_exit=returned['returncode']==0 and not returned['forced_exit']
                            self.messages['request']=cloud.request_value(spec,'RESUME',
                                checkpoint_sha256=value['checkpoint_sha256'])
                    return Reply(dict(id=spec[role+'_id'],name=spec['run_id']+'_'+role,
                        parents=[spec['folder_id']],description=json.dumps(self.messages[role]),shared=False,trashed=False))
            drive=Drive()
            def local_spawn(**kwargs):
                kwargs['cwd']=str(root)
                return spawn(**kwargs)
            with patch.object(cloud,'spawn',local_spawn):
                result=cloud.rehearse(spec,evidence,sys.executable,dict(__import__('os').environ),
                    source,root,rows,drive,spec['deadline_monotonic'])
            self.assertTrue(drive.pause_saw_clean_exit)
            self.assertEqual(result['status'],'NATIVE_LIVE_CONTROL_COMPUTED')
            self.assertEqual(result['cumulative_counts']['active_queries'],1)
            self.assertEqual(result['cumulative_counts']['controls'],12)
            identities=[r['identity'] for r in result['process_proofs']]
            self.assertNotEqual((identities[0]['pid'],identities[0]['os_creation_identity']),
                                (identities[1]['pid'],identities[1]['os_creation_identity']))
            self.assertTrue((evidence/'case/live_control/STOP.json').exists())
            self.assertFalse((evidence/'case/QUALIFICATION_STOP.json').exists())
            self.assertFalse(result['historical_reference_recomputed'])


if __name__=='__main__': unittest.main()
