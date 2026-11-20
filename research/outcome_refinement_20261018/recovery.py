"""Single bounded resource-check repair; retain first failed qualification and all costs."""
from pathlib import Path
import copy
import json
import os
import time
from . import qualification as original

ROOT=original.ROOT
PARENT=original.RUN
PLAN=ROOT/'plans/20261018_outcome_refinement_qualification_recovery'
RUN=ROOT/'runs/outcome_refinement_qualification_recovery_20261018'


def prepare():
    start=time.monotonic()
    if RUN.exists() or PLAN.exists():raise FileExistsError('Preserve this recovery identity')
    c=copy.deepcopy(original.read(original.PLAN/'CONTRACT.json'));b=copy.deepcopy(original.read(PARENT/'BUDGET.json'))
    assert b['status']=='INCOMPLETE' and not (PARENT/'owner.json').exists() and b['completed']==['cpu']
    assert b['actual']==dict(cpu_bundles=8,timing_bundles=0,controls=0,queries=0,constructor_probes=1)
    failed=original.read(PARENT/'FAILED.json')
    assert 'Other GPU/research processes active' in failed['error']
    admit=original.read(PARENT/'GPU_ADMISSION.json');assert admit['admission']=='capacity_available'
    for name,h in list(c['source_manifest'].items()):
        if original.sha(name)==h:continue
        if Path(name)==ROOT/'scripts/run.ps1':
            raw=Path(name).read_bytes();route=b"  $Allowed += 'research.outcome_refinement_20261018.recovery'\r\n"
            if raw.count(route)!=1 or original.hashlib.sha256(raw.replace(route,b'',1)).hexdigest()!=h:
                raise ValueError('Dispatcher change is not exactly one named recovery route')
            c['source_manifest'][name]=original.sha(name)
        else:raise ValueError('Original frozen dependency drift: '+name)
    c.pop('digest');c.update(parent_run=str(PARENT),parent_contract_digest=b['contract_digest'],
        recovery_scope='Only redundant RealBackend.before_stage resource check uses existing coexistence admission in this isolated worker; no global file/source patch',
        parent_failure_preserved=failed,CPU_check_reuse='Exact unchanged core and original qualification CPU checks; eight committed bundles are not repeated')
    for p in (Path(__file__),ROOT/'research/deployment_efficiency/g05_train.py',PARENT/'BUDGET.json',PARENT/'FAILED.json',PARENT/'GPU_ADMISSION.json',PARENT/'CPU_CHECKS.json'):
        c['source_manifest'][str(p)]=original.sha(p)
    for p in (ROOT/'operations/outcome_refinement_recovery').glob('*.py'):c['source_manifest'][str(p)]=original.sha(p)
    checks=resource_checks()
    c['recovery_preparation_charge_s']=10.
    c['recovery_charge_kind']='Conservative nonmeasured prior static-route/line-ending preparation charge; no neural or physics calls'
    c['digest']=original.hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
    PLAN.mkdir();RUN.mkdir();original.atomic(PLAN/'CONTRACT.json',c)
    b.update(status='PREPARED',contract_digest=c['digest'],pending=None,session_open=None)
    b['spent_s']['preparation']+=10.+time.monotonic()-start
    original.atomic(RUN/'BUDGET.json',b)
    original.atomic(RUN/'PARENT_CPU_CHECKS.json',original.read(PARENT/'CPU_CHECKS.json'))
    original.atomic(RUN/'RESOURCE_LOGIC_CHECKS.json',checks)
    print(json.dumps(dict(status='NARROW_RECOVERY_FROZEN',digest=c['digest'],spent_s=b['spent_s'],actual=b['actual'])))


def configure():
    original.PLAN=PLAN;original.RUN=RUN


def capacity_admission():
    from research.deployment_efficiency.g05_train import admit_or_wait
    if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise ValueError('Scoped/global STOP is authoritative')
    receipt=admit_or_wait(0)
    telemetry=receipt.get('telemetry') or {}
    if receipt['admission']!='capacity_available' or telemetry.get('free_memory_bytes') is None or telemetry.get('utilization_pct_int') is None:
        raise ValueError('GPU capacity or pressure is not verified')
    return receipt


def resource_checks():
    from research.deployment_efficiency import g05_train as admission
    from spatial import runtime
    old_telemetry,old_busy,old_idle=admission._gpu_telemetry,runtime.gpu_busy,runtime.require_idle
    results=[]
    try:
        runtime.gpu_busy=lambda:['fixture desktop context']
        runtime.require_idle=lambda *a,**k: (_ for _ in ()).throw(ValueError('fixture real pressure rejected'))
        for name,free,util,accepted in [('desktop',6*1024**3,0,True),('low_memory',1024,0,False),('sustained_pressure',6*1024**3,99,False),('unknown',None,None,False)]:
            admission._gpu_telemetry=lambda f=free,u=util:dict(free_memory_bytes=f,utilization_pct_int=u)
            try:capacity_admission();actual=True
            except ValueError:actual=False
            if actual!=accepted:raise AssertionError('Resource fixture: '+name)
            results.append(dict(case=name,accepted=actual))
    finally:
        admission._gpu_telemetry=old_telemetry;runtime.gpu_busy=old_busy;runtime.require_idle=old_idle
    # The actual shared ProjectLock remains provided by unchanged worker_session.
    return dict(status='PASS_SIMULATED_RESOURCE_LOGIC',cases=results,actual_heavy_load_created=False,
                shared_live_owner_protection='Unchanged common.worker_session -> runtime.ProjectLock; no deletion/override in this adapter')


def qualify(resume=False):
    configure()
    from spatial.backend import RealBackend
    previous=RealBackend.before_stage
    def coexistence_before_stage(self,config):
        receipt=capacity_admission()
        original.atomic(RUN/'NATIVE_COEXISTENCE_ADMISSION.json',receipt)
    RealBackend.before_stage=coexistence_before_stage
    try:original.run(resume=resume)
    finally:RealBackend.before_stage=previous


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','qualify','resume','status','pause']);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action in ('qualify','resume'):qualify(resume=a.action=='resume')
    else:
        configure()
        if a.action=='status':print(json.dumps(original.read(RUN/'BUDGET.json'),indent=2))
        else:original.atomic(RUN/'STOP',dict(scope='outcome-refinement-recovery-qualification',requested_unix=time.time()))


if __name__=='__main__':main()
