"""Independent tiny-Native contract only after saved CPU acceptance."""
from pathlib import Path
import json
import shutil
import subprocess
import time


def admit(out,macro):
    from . import runtime as rt
    rt.sources()
    if rt.read(out/'CPU_VERIFICATION.json')['status']!='PASS_CPU_PUBLIC_PRODUCER_CALLGRAPH':return dict(status='NOT_ADMITTED_CPU')
    if (rt.ROOT/'STOP').exists():return dict(status='NOT_ADMITTED_USER_STOP')
    if (rt.ROOT/'.runtime/campaign.lock').exists():return dict(status='PENDING_EXISTING_RENDER_OWNER')
    if shutil.disk_usage(out).free<2*1024**3+64*1024**2:return dict(status='PENDING_DISK_FLOOR')
    # Observe actual compute ownership and capacity; desktop GPU use is allowed.
    memory=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
    compute=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
    if memory.returncode or compute.returncode:return dict(status='PENDING_GPU_TELEMETRY_UNKNOWN')
    free=int(memory.stdout.strip().splitlines()[0]);owners=[x for x in compute.stdout.splitlines() if x.strip()]
    if free<512 or owners:return dict(status='PENDING_GPU_OWNER_OR_CAPACITY',free_MiB=free,compute_owners=owners)
    c=rt.read(out/'NATIVE_TEMPLATE.json');seed=c['technical_seed']
    # Read allocation metadata only, never confirmation observations.
    allocation=rt.ROOT/'reports/20261019_l2_qualification_repair_v1/ROOT_POOL_PROPOSAL.json'
    def integers(v):
        if type(v) is int:return {v}
        if isinstance(v,dict):return set().union(*(integers(x) for x in v.values())) if v else set()
        if isinstance(v,list):return set().union(*(integers(x) for x in v)) if v else set()
        return set()
    excluded=integers(rt.read(allocation))|set(range(2036102100,2036102164))|set(range(2036102200,2036102212))|{2036101900,2036102000,2036102010,2036102011,2036102029,2036102030,2036102031}
    if seed in excluded:return dict(status='NOT_ADMITTED_TECHNICAL_ROOT_COLLISION')
    c.update(start_wall=time.time(),cpu_verification_sha256=rt.sha(out/'CPU_VERIFICATION.json'),authority=macro['authority'],technical_role='Engineering only; known-allocation-disjoint, global pretraining overlapUNKNOWN')
    c['digest']=rt.sha_json(c);run=rt.case_path('native');run.mkdir(parents=True)
    rt.raw_write(run/'CONTRACT.json',c)
    return dict(status='ADMITTED',contract_digest=c['digest'],technical_seed=seed,free_MiB=free,compute_owners=owners,
        source_manifest_sha256=rt.sha(out/'SOURCE_MANIFEST.json'),CPU_gate_sha256=c['cpu_verification_sha256'],controls_cap=6,physics_cap=300,renders_cap=16,learned_model_calls=0)
