"""Operational P2 recovery overlay. Native science/code/request/budgets stay frozen.

The overlay resolves a stale training progress label only after verifying its committed
head, and detaches the native coordinator from the launcher job. No experiment starts
without the explicit Resume action and --execute.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

LAB=Path(__file__).resolve().parent
sys.path.insert(0,str(LAB/'src'))
BINDING=LAB/'p2_recovery_binding.json'

def binding():
    from manipulation_lab.storage import read_json,file_hash
    cfg=read_json(BINDING)
    if file_hash(Path(__file__))!=cfg['adapter_sha256']: raise ValueError('P2 recovery adapter identity drift')
    operation=Path(cfg['operation']).resolve()
    operation.relative_to((LAB/'.runtime/control/operations').resolve())
    if file_hash(operation/'request.json')!=cfg['request_sha256']: raise ValueError('bound P2 request drift')
    return cfg,operation

def verified_head(plan):
    import torch
    from manipulation_lab.storage import inside,read_json,file_hash
    from manipulation_lab.residual_contract import head_unit,committed_head
    from manipulation_lab.terminal_residual import load_head
    unit=head_unit(plan); run=inside(unit['run']); report=read_json(run/'TRAINING_REPORT.json')
    head=committed_head(plan); receipt=read_json(head/'head.json'); manifest=read_json(run/'manifest.json')
    if report['status']!='COMPLETE' or report['updates_run']!=plan['training']['updates']: raise ValueError('P2 endpoint incomplete')
    if report['identity_hash']!=manifest['identity_hash'] or receipt['training_identity']!=manifest['identity_hash']: raise ValueError('P2 training identity mismatch')
    base_sha=plan['models'][0]['checkpoint_sha256']
    if report['base_checkpoint_sha256']!=base_sha or receipt['base_checkpoint_sha256']!=base_sha: raise ValueError('P2 base endpoint drift')
    if receipt['step']!=plan['training']['updates']: raise ValueError('P2 head step mismatch')
    if file_hash(run/'source.zip')!=manifest['source_archive_sha256']: raise ValueError('P2 training source archive changed')
    load_head(head,expected_base_sha256=base_sha,torch=torch)
    return run,report

def verified_progress(path,original,head_run,head_report):
    old=original(path)
    if Path(path).resolve()!=Path(head_run).resolve(): return old
    return {**(old or {}),'status':'COMPLETE','done':head_report['updates_run'],'total':head_report['updates_requested'],
            'elapsed_seconds':head_report['elapsed_seconds'],'basis':'checksum verified committed head; terminal telemetry was stale'}

def snapshot():
    from manipulation_lab.storage import read_json
    from manipulation_lab.runtime import owner_alive
    cfg,operation=binding(); state=read_json(operation/'state.json'); token=read_json(operation/'process.json')
    alive=owner_alive(token)
    report=LAB/'.runtime/training/cubeplace_residual_20261011_B_886102/TRAINING_REPORT.json'
    head=read_json(report) if report.exists() else {}
    evaluation=LAB/'runs/evaluation/cubeplace_residual_20261011_B_886102_residual'
    result={'operation':str(operation),'stored_status':state['status'],'owner_alive':alive,
            'observed_status':'OWNER_EXITED_REQUIRES_RESUME' if state['status']=='RUNNING' and not alive else state['status'],
            'head_complete':head.get('complete',False),'head_updates':head.get('updates_run',0),
            'evaluation_directory_exists':evaluation.exists(),'new_operation_created':False}
    return result

def install_overlay(operation,plan):
    from manipulation_lab import horizon_runtime as native,operator
    from manipulation_lab.storage import write_json
    import psutil
    head_run,head_report=verified_head(plan)
    original=native.read_progress
    native.read_progress=lambda path:verified_progress(path,original,head_run,head_report)
    def detached(op,*,python=None,env=None,command=None):
        if Path(op).resolve()!=operation.resolve(): raise ValueError('P2 recovery operation mismatch')
        args=[str(python or LAB/'.venv-train/Scripts/python.exe'),'-u','-B',str(Path(__file__)),'worker','--execute']
        flags=(subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB) if os.name=='nt' else 0
        with (op/'coordinator.log').open('ab',buffering=0) as log:
            process=subprocess.Popen(args,cwd=LAB,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                creationflags=flags,close_fds=True,start_new_session=os.name!='nt')
        write_json(op/'process.json',{'pid':process.pid,'created':psutil.Process(process.pid).create_time()},replace=True)
        return {'operation':str(op),'pid':process.pid,'status':'DISPATCHED','new_operation':False}
    operator._spawn=detached

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['preview','resume','worker','status','monitor','pause']); p.add_argument('--execute',action='store_true'); a=p.parse_args(argv)
    from manipulation_lab import horizon_runtime as native
    from manipulation_lab.storage import write_json,file_hash
    cfg,operation=binding()
    if a.action=='status': print(json.dumps(snapshot(),ensure_ascii=False,indent=2)); return 0
    if a.action=='monitor':
        while True:
            print('\033[2J\033[HP2 recovery | READ ONLY | Q closes observation')
            print(json.dumps(snapshot(),ensure_ascii=False,indent=2),flush=True)
            for _ in range(20):
                if os.name=='nt':
                    import msvcrt
                    if msvcrt.kbhit():
                        key=msvcrt.getwch()
                        if key in ('\x00','\xe0'):msvcrt.getwch()
                        elif key.lower()=='q':return 0
                time.sleep(.1)
    request=native.verify_request(operation); native.verify_preparation(native.RESIDUAL_PLAN_PATH)
    head_run,report=verified_head(request['plan'])
    if a.action=='preview' or not a.execute:
        print(json.dumps({**snapshot(),'adapter_ready':True,'executed':False,'verified_head':str(head_run)},ensure_ascii=False,indent=2)); return 0
    if a.action=='pause':
        from manipulation_lab.operator import pause
        print(json.dumps(pause(operation),ensure_ascii=False)); return 0
    install_overlay(operation,request['plan'])
    receipt={'kind':'P2 operational recovery overlay','adapter_sha256':file_hash(Path(__file__)),
             'verification_sha256':cfg['verification_sha256'],'request_sha256':cfg['request_sha256'],
             'scientific_inputs_changed':False,'budget_changed':False,'new_training_updates':0,
             'authorized_action':'user manually selected exact-operation recovery','at':time.time()}
    if file_hash(LAB/cfg['verification_file'])!=cfg['verification_sha256']: raise ValueError('P2 overlay verification changed')
    write_json(operation/'operational_overlays'/f'{time.time_ns()}.json',receipt)
    result=native.resume(operation) if a.action=='resume' else native.worker(operation)
    print(json.dumps(result,ensure_ascii=False,indent=2)); return 0

if __name__=='__main__': raise SystemExit(main())
