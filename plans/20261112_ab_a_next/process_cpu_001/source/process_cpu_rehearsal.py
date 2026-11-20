"""Actual Linux process/source handshake rehearsal; no native qualification."""
import os
from pathlib import Path
import platform
import sys
import time

from qualification_process import spawn,sha,read,publish,require


def run(work,deadline):
    work=Path(work).resolve();entry=work/'process_fixture_entry.py'
    environment={k:v for k,v in os.environ.items() if not k.startswith(('KAGGLE','PYTHON','DOASTRA','AWS_'))
        and k not in {'LD_PRELOAD','GOOGLE_APPLICATION_CREDENTIALS'}}
    def child(name,payload,**extra):
        args=dict(python=sys.executable,environment=environment,source_root=work,entry_module='process_fixture_entry',
            source_sha256=sha(entry),payload=payload,directory=work/'process'/name,cwd='/kaggle/working',deadline=deadline)
        args.update(extra);return spawn(**args)
    first=child('start',{'value':0})
    state=work/'FIXTURE_STATE.json';publish(state,dict(value=first['payload']['value'],fixture_only=True))
    second=child('resume',{'value':read(state)['value']})
    require(second['payload']['value']==2,'Serialized fixture cursor differs')
    require(first['identity']['os_creation_identity']!=second['identity']['os_creation_identity']
        or first['identity']['pid']!=second['identity']['pid'],'Fresh process identity reused')
    try:child('start',{'value':0})
    except FileExistsError:duplicate_refused=True
    else:raise ValueError('Completed process fixture was replayed')
    try:child('wrong-source',{'value':0},source_sha256='0'*64)
    except ValueError:source_refused=True
    else:raise ValueError('Changed source was accepted')
    require(not (work/'process/wrong-source').exists(),'Wrong source created a process directory')
    try:child('failure',{'value':0,'fail':True})
    except ValueError:failure_retained=True
    else:raise ValueError('Expected fixture failure was not retained')
    failure=read(work/'process/failure/RESULT.json')
    require(failure['status']=='CHILD_FAILED' and failure['error_type']=='ValueError','Fixture failure receipt differs')
    proofs=[]
    for name in ('start','resume','failure'):
        folder=work/'process'/name;gate=read(folder/'OS_VERIFIED.json');returned=read(folder/'RETURN.json')
        require(gate['status']=='OS_PROCESS_SOURCE_VERIFIED' and returned['forced_exit'] is False,'Process gate/exit differs')
        require((returned['returncode']==0)==(name!='failure'),'Actual child return code differs')
        proofs.append(dict(case=name,identity=gate['ready']['identity'],gate_sha256=sha(folder/'OS_VERIFIED.json'),
            result_sha256=sha(folder/'RESULT.json'),return_sha256=sha(folder/'RETURN.json'),returncode=returned['returncode']))
    require(time.monotonic()<deadline,'CPU process rehearsal deadline reached')
    return dict(status='CLOUD_OS_PROCESS_REHEARSAL_PASS',system=platform.system(),executed_processes=3,proofs=proofs,
        duplicate_refused=duplicate_refused,source_mismatch_refused=source_refused,expected_child_failure_retained=failure_retained,
        native_calls=0,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,native_qualified=False,
        automatic_replay=False,interpretation='Actual OS/source gate and serialized CPU fixture continuation only;no MuJoCo/CUDA replay tested')
