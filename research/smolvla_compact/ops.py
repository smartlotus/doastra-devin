"""Prepare, launch and observe only the explicitly named SmolVLA compact run."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from . import worker as w
from .storage import atomic,sha

ROOT=w.c.ROOT
PWSH=Path('C:/Users/28389/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/powershell/pwsh.exe')
ENTRY=ROOT/'operations/smolvla_compact/entry.ps1'


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def prepare():
    w.bootstrap();w.c.require_qualification()
    if w.RUN.exists():raise FileExistsError('Existing immutable run; do not prepare again')
    parent=read(w.PARENT/'CONTRACT.json')
    c={'id':'smolvla_compact_pilot_20261018_v1','scope':'Full pretrainedBase finite PushT simulation adaptation; storage-optimized execution revision',
       'authority':'Human user2026-10-18:现在开跑smolva的真实部署;checkpoint弄少一点;在当前磁盘空间条件下跑完整个. MuJoCosimulationonly, no physicalrobot.',
       'execution_authorized':True,'parent_contract_sha256':sha(w.PARENT/'CONTRACT.json'),
       'scientific_design':'Unchanged166/21/21 andtrain-onlystats; one250conditional1000recipe; Basepaired12roots; samelearningbehaviorgate',
       'roots':parent['evaluation']['development_roots'],'promotion':parent['promotion_at_250'],
       'recipe':parent['recipe'],'base_binding':{'repo':'lerobot/smolvla_base','revision':w.c.BASE_REVISION,
           'source_file':str(w.c.BASE/'model.safetensors'),'sha256':sha(w.c.BASE/'model.safetensors'),
           'config_sha256':sha(w.c.BASE/'config.json'),'vlm_revision':w.c.VLM_REVISION},
       'caps':{'wall_total_s':12000,'first250_training_s':1800,'training_s':7200,'evaluation_s':3600,
           'optimizer_updates':1000,'engineering_optimizer_updates':3,'engineering_process_seconds':120,
           'engineering_total_seconds':240,'validation_forwards':252,'episodes':36,'controls':36000,'queries':6012,'flow_steps':60120,
           'output_bytes':4*2**30,'free_floor_bytes':2*2**30,'host_available_min_bytes':2*2**30,'VRAM_free_min_MiB':6000},
       'resource_revision':'Newcompactprospectivecapacityqualification uses>=2GiBavailableaftertorchimport; scientificstart additionally requires twofresh-processrealcapacitypasses. No oldrun3GiBgatechanged. ActualRSS/VRAM/disk recorded; stop onOOM/floor/cap. Fewer frozenweightcopies andnoextra live-modelcopy.',
       'retention':{'frozenVLM':'reconstruct fromalreadycachedimmutableBase; verifyfrozenmanifestandsourceSHA, never arithmeticdelta',
           'heads':[0,250,500,1000],'head_format':'all155rawtrainabletensors, originaldtype, config/processors/Base+frozenreference',
           'full_recovery':'twoalternatingatomicbundles, 25updatecadence andcleanSTOP, preservepriorgeneration untilnewvalidated',
           'permanent250':'milestone_250_full.pt withAdam/scheduler/RNG/exactsampler/cumulativebudget',
           'permanent1000':'LATEST.json andtwofinalrollings, finalpointersealedonceCOMPLETE',
           'temporarypeak':'two recovery archives plus atomicthird, allheads/milestone250/traces/images must fit4GiB',
           'allowed_retirement':'Onlythisnewrun temporaryqualification_u1.pt afterfreshprocessequivalencereceipt; rollingoldslot atomicallysuperseded. Neverolderresearchdata.'},
       'pause_boundary':'optimizerstep; validation block63forwards; closedloopepisode<=1000controls. Requestsdeferred withinvalidation/episode, allrecordedcontrols retained. No mid-episode restart/resample.',
       'existing_user_STOP':(ROOT/'STOP').exists(),'evaluation':parent['evaluation'],
       'unknowns':['exacthistoricalcollector','causal actionlag','tasklearning effectiveness','physicalrobotworkspace'],
       'web_review':'webhelp/chatgpt_review/c_smolvla_compact_launch_20261018_v1/LOCAL_REVIEW.md',
       'stopping':['frozenidentitydrift','nonfinite/missinggradients','restoreinequality','diskfloor/cap','count/wallcap','STOP','250behaviorgatefail'],
       'negative_result':'Closeexactpilotat250whenpromotefalse; noextra750/seed/recipe rescue. Completionofbudgetpathdoesnotmeanmethodsuccess.'}
    c['contract_digest']=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    atomic(w.PLAN/'CONTRACT.json',c)
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    train=read(w.PARENT/'EPISODE_SPLITS.json')['episode_ids']['train']
    table=pa.concat_tables([pq.read_table(p,columns=['episode_index','index']) for p in sorted((w.c.DATA/'data').glob('*/*.parquet'))]).to_pydict()
    eligible=np.asarray(table['index'])[np.isin(table['episode_index'],train)]
    generator=np.random.RandomState(18102030);indices=generator.permutation(eligible)[:1000].astype(int).tolist()
    atomic(w.PLAN/'BATCH_PLAN.json',{'indices':indices,'seed':18102030,'epochs':1,'sampling':'fixedpermutationfirst1000; exactcursorincheckpoint','trainframes':len(eligible)})
    freeze_paths=[*(ROOT/'research/smolvla_compact').glob('*.py'),ENTRY,
          ROOT/'tests/test_smolvla_compact.py',w.PLAN/'CONTRACT.json',w.PLAN/'BATCH_PLAN.json',
          *w.PARENT.glob('*.json'),ROOT/'research/smolvla_repair_20261018/core.py',
          ROOT/'reports/smolvla_c_stage_20261018/CONFIG_QUALIFICATION.json',
          ROOT/'webhelp/chatgpt_review/c_smolvla_compact_launch_20261018_v1/LOCAL_REVIEW.md']
    atomic(w.PLAN/'SOURCE_FREEZE.json',{str(p):sha(p) for p in freeze_paths})
    w.RUN.mkdir(exist_ok=False);w.REPORT.mkdir(parents=True,exist_ok=True)
    state={'status':'PREPARED','contract_digest':c['contract_digest'],'phase':'base','step':0,'pending':None,
           'session_open':False,'recovery_generation':0,'spent_s':{},
           'used':dict.fromkeys(['qualification_updates','optimizer_updates','validation_forwards','episode_resets','episodes_committed','chunk_queries','controls'],0)}
    atomic(w.RUN/'BUDGET.json',state);atomic(w.RUN/'PIPELINE_STATE.json',state)
    atomic(w.RUN/'MANIFEST.json',{'contract_digest':c['contract_digest'],'scope':c['scope'],'source_freeze_sha256':sha(w.PLAN/'SOURCE_FREEZE.json')})
    print(json.dumps({'status':'PREPARED','run':str(w.RUN),'contract_digest':c['contract_digest']},indent=2))


def launch(resume=False):
    import psutil
    from .control_support import verify_manual_state,verify_seal,inspect_resources
    from .monitor import owner_live
    state=read(w.RUN/'BUDGET.json')
    token=read(w.RUN/'owner.json') if (w.RUN/'owner.json').exists() else None
    verify_manual_state(state,resume,owner_live(token))
    if (ROOT/'STOP').exists():raise RuntimeError('Project-wide STOP exists; resolve through project owner, not this launcher')
    if not resume and (w.RUN/'STOP').exists():raise RuntimeError('Run-scoped STOP exists before launch; inspect its origin')
    proof=read(w.REPORT/'ACTUAL_RESTORE_QUALIFICATION.json')
    if not proof['pass'] or not proof['fresh_process_equivalence'] or proof['optimizer_calls']!=3 or proof['contract_digest']!=state['contract_digest']:
        raise ValueError('Actual fresh-process recovery qualification does not match this run')
    w.c.require_qualification();verify_seal(w.PLAN)
    resources=inspect_resources(read(w.PLAN/'CONTRACT.json'))
    if not resources['pass']:raise RuntimeError('Launch refused before dispatch:\n'+'\n'.join(resources['errors']))
    folder=ROOT/'.runtime/smolvla_compact_pilot_20261018';folder.mkdir(parents=True,exist_ok=True)
    suffix='resume_'+str(time.time_ns()) if resume else 'launch'
    request=folder/(suffix+'.json')
    if request.exists():
        prior_exit=folder/(suffix+'_exit.json')
        if not prior_exit.is_file():raise FileExistsError('Retained request has no verified exit; inspect log/worker, do not double-launch')
        # Only a known, pre-work launch refusal may be tried again by another
        # explicit manual click. Never retry scientific failures or UNKNOWN.
        if resume or read(prior_exit).get('returncode')==0 or state.get('step')!=0 or any(state.get('used',{}).values()):
            raise RuntimeError('Prior request is not a verified pre-work refusal')
        archive=folder/('prework_refusal_'+str(time.time_ns()));archive.mkdir()
        for path in folder.glob(suffix+'*'):
            if path.is_file():path.rename(archive/path.name)
    data={'project_root':str(ROOT),'command_line':subprocess.list2cmdline([sys.executable,'-B','-u','-m','research.smolvla_compact.ops','child','--request',str(request)]),
          'worker_argv':[str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/run.ps1'),'smolvla-compact','Continue' if resume else 'Run'],
          'log':str(folder/(suffix+'.log')),'exit':str(folder/(suffix+'_exit.json')),'contract_digest':state['contract_digest']}
    with request.open('x',encoding='utf8') as f:json.dump(data,f,indent=2)
    result=subprocess.run([str(PWSH),'-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'tools/research_wait/detach.ps1'),'-Request',str(request)],capture_output=True,text=True,timeout=25,check=True)
    pid=int(result.stdout.strip().splitlines()[-1]);p=psutil.Process(pid)
    receipt={'pid':pid,'created':p.create_time(),'status':'DETACHED_WRAPPER_CREATED','request':str(request),'log':data['log']}
    atomic(folder/(suffix+'_dispatch.json'),receipt)
    # Acknowledge only actual wrapper/owner state; do not call dispatch success
    # a completed training run. Late acknowledgement does not resend.
    deadline=time.monotonic()+8
    while time.monotonic()<deadline:
        if (w.RUN/'owner.json').exists():
            owner=read(w.RUN/'owner.json')
            if owner_live(owner):receipt.update(status='WORKER_STARTED',worker=owner);break
        if Path(data['exit']).exists():
            exit_record=read(data['exit']);receipt.update(status='WORKER_EXITED_DURING_STARTUP',exit=exit_record);break
        time.sleep(.2)
    print(json.dumps(receipt,indent=2))
    print('Worker is detached. You may close this launcher, GPT and the monitor.\nMonitor_SmolVLA_Compact.bat opens the read-only live view.')
    if receipt['status']=='WORKER_EXITED_DURING_STARTUP' and receipt['exit']['returncode']:
        print(Path(data['log']).read_text(encoding='utf8')[-5000:]);raise RuntimeError('Worker rejected startup; see log above')


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','resume','child','status','pause','monitor','check']);p.add_argument('--request');p.add_argument('--once',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action in ('launch','resume'):launch(a.action=='resume')
    elif a.action=='child':
        request=read(a.request)
        with Path(request['log']).open('x',encoding='utf8') as log:
            done=subprocess.run(request['worker_argv'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        atomic(request['exit'],{'returncode':done.returncode,'ended_unix':time.time()});raise SystemExit(done.returncode)
    elif a.action=='pause':
        state=read(w.RUN/'BUDGET.json')
        if state['status']!='RUNNING':raise ValueError('Onlyrunning taskacceptspause')
        atomic(w.RUN/'STOP',{'scope':str(w.RUN),'requested':time.time()});print('Pause requested; boundary is nextoptimizerstep/validationblock/episode, notimmediatekill')
    elif a.action in ('monitor','status'):
        from .monitor import main as monitor
        monitor(once=a.once or a.action=='status')
    elif a.action=='check':
        from .control_support import inspect_resources,verify_seal
        w.c.require_qualification();verify_seal(w.PLAN)
        result=inspect_resources(read(w.PLAN/'CONTRACT.json'));print(json.dumps(result,indent=2));print('CHECK ONLY: no worker/model/training launched')
        if not result['pass']:raise SystemExit(2)


if __name__=='__main__':main()
