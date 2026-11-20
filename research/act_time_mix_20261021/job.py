"""One finite MX job in an already restored environment, using public Drive APIs.

Public lifecycle owner provides the exact endpoint, environment Python and
access-only transport. This module never allocates, refreshes credentials or
releases another owner's instance. The endpoint controller must confirm release.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import shutil
import tarfile
import time
import traceback


def execute(config):
    cfg=json.loads(Path(config).read_text());root=Path(cfg['package_root']).resolve()
    run=Path(cfg['run_root']).resolve();run.mkdir(parents=True,exist_ok=False)
    spec=importlib.util.spec_from_file_location('mx_public_transport',cfg['transport_path'])
    tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
    api=tr.DriveAPI(tr.ShortAuth(cfg['access_path']));store=tr.Store(api,private=run/'private')
    store.bind_namespace(cfg['namespace'],cfg['line_id'])
    limits=cfg['storage']
    for key in ('min_free_bytes','checkpoint_reserve_bytes','max_output_bytes'):
        if type(limits[key]) is not int or limits[key]<=0:raise ValueError('Positive storage limit required: '+key)
    def storage():
        used=sum(p.stat().st_size for p in run.rglob('*') if p.is_file())
        if used+limits['checkpoint_reserve_bytes']>limits['max_output_bytes']:
            raise RuntimeError('Output plus next checkpoint reserve exceeds capacity')
        if shutil.disk_usage(run).free<limits['min_free_bytes']+limits['checkpoint_reserve_bytes']:
            raise RuntimeError('Actual free disk cannot safely save next generation')
    def put(path,label):
        return store.put(path,cfg['line_id'],'MX01-'+cfg['case_id'][:12]+'-'+label,tr.digest(path)['sha256'],path.stat().st_size)
    def state(phase,**kw):tr.save(run/'STATE.json',dict(phase=phase,utc=time.time(),endpoint=cfg['endpoint'],case_id=cfg['case_id'],**kw))
    def invoke(module,*args,label):
        with (run/(label+'.log')).open('x') as log:
            p=subprocess.run([cfg['python'],'-B','-m',module,*map(str,args)],cwd=root,env=env,
                stdout=log,stderr=subprocess.STDOUT)
        tr.save(run/(label+'_EXIT.json'),dict(returncode=p.returncode,utc=time.time()))
        if p.returncode:raise RuntimeError(label+' exited '+str(p.returncode))
    env=dict(os.environ,PYTHONPATH=str(root),CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1')
    status='MX01_MINIMAL_LOOP_FAILED';failure=None;receipts=[]
    try:
        state('PROVIDER_PROBE')
        probe=run/'probe.json';tr.save(probe,dict(endpoint=cfg['endpoint'],case_id=cfg['case_id']))
        receipts.append(put(probe,'PROBE'))
        state('PRODUCTION_PREFLIGHT')
        storage()
        module='research.act_time_mix_20261021.driver'
        invoke(module,'preflight','--root',root,label='preflight')
        invoke('research.act_time_mix_20261021.verify_torch',label='loss_autograd')
        for arm in ('C0','C1'):
            for mode in ('A','B'):
                state(arm+'_'+mode)
                storage()
                invoke(module,mode,'--root',root,'--run',run/'training','--arm',arm,label=arm+'_'+mode)
                # Persist each completed arm-process boundary before starting another.
                # All completed generations are retained. Failure blocks downstream work.
                if mode=='A':
                    paths=[(run/'training'/arm/'step2.pt',arm+'-STEP2')]
                    if arm=='C0':paths.insert(0,(run/'training/ENGINEERING_THETA0.pt','THETA0'))
                    for path,label in paths:
                        storage()
                        receipts.append(put(path,label))
                        tr.save(run/(label+'_PROVIDER.json'),receipts[-1])
        invoke(module,'summary','--root',root,'--run',run/'training',label='summary')
        status='MX01_MINIMAL_LOOP_PROVIDER_SAVED_PENDING_RELEASE'
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    finally:
        calls=[]
        for p in (run/'training').glob('*/*_CALLS.jsonl'):
            calls.extend(json.loads(s) for s in p.read_text().splitlines())
        actual={key:sum(x['event']==key for x in calls) for key in
            ('current_forward','anchor_forward','backward','optimizer_returned')}
        tr.save(run/'RESULT.json',dict(status=status,failure=failure,calls=actual,formal_updates=0,native_rollouts=0,
            receipts=receipts,endpoint=cfg['endpoint'],case_id=cfg['case_id'],release='CONTROLLER_CONFIRMATION_REQUIRED'))
        small=run/'evidence.tar'
        with tarfile.open(small,'x') as tf:
            for p in sorted(run.rglob('*')):
                if p.is_file() and p.suffix in ('.json','.jsonl','.log') and 'private' not in p.relative_to(run).parts:
                    tf.add(p,arcname=p.relative_to(run).as_posix(),recursive=False)
        receipt=put(small,'EVIDENCE');tr.save(run/'EVIDENCE_PROVIDER.json',receipt)
        state('FINISHED',result=status,calls=actual,evidence=receipt)
    return status


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('config');a=p.parse_args();print(execute(a.config))
