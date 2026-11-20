"""Task-specific CUDA admission for the small frozen-head diagnostic.

Ownership, GPU serialization and admission are explicit separate capabilities.
No shared historical guard is modified; no process or lock is forcibly removed.
"""
import statistics
import subprocess
import time
from contextlib import contextmanager
from research.skill_recovery import common
from research.followup_suite.resources import wait_for_lab, lab_busy

POLICY = {'estimated_runtime_reserve_MiB':1024,'desktop_margin_MiB':1024,
          'minimum_free_MiB':2048,'sample_count':3,'sample_interval_seconds':1,
          'maximum_median_device_utilization_pct':70,'known_lab_wait_seconds':30,
          'basis':'<1MiB parameters/head,8 inputs; conservative1GiB CUDA runtime reserve plus1GiB desktop margin; qualified peak recorded separately'}


def capacity_decision(samples,known_exclusive_owner,policy=POLICY):
    if known_exclusive_owner:return 'known_exclusive_owner'
    if len(samples)!=policy['sample_count']:return 'telemetry_missing'
    if any(s.get('free_MiB') is None or s.get('util_pct') is None for s in samples):return 'telemetry_missing'
    if min(s['free_MiB'] for s in samples)<policy['minimum_free_MiB']:return 'capacity_shortfall'
    if statistics.median(s['util_pct'] for s in samples)>=policy['maximum_median_device_utilization_pct']:return 'sustained_compute_pressure'
    return 'capacity_allows_coexistence'


def sample():
    p=subprocess.run(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],
                     capture_output=True,text=True,timeout=10,check=True)
    values=p.stdout.strip().splitlines()[0].split(',')
    if len(values)!=3 or 'RTX 5060' not in values[0]:raise ValueError('required discrete NVIDIA identity not verified')
    return {'name':values[0].strip(),'free_MiB':float(values[1]),'util_pct':float(values[2]),'utc':common.now_utc()}


@contextmanager
def session(run):
    from spatial.runtime import ProjectLock
    # Reuse run ownership/source/STOP semantics only. CUDA admission below
    # replaces the legacy any-PID check; inference itself requires CUDA:0.
    with common.worker_session(run,stage='CUDA frozen-head diagnostic ownership'):
        with ProjectLock(run):
            wait_for_lab(run,timeout=POLICY['known_lab_wait_seconds'])
            samples=[]
            for i in range(POLICY['sample_count']):
                samples.append(sample())
                if i+1<POLICY['sample_count']:time.sleep(POLICY['sample_interval_seconds'])
            decision=capacity_decision(samples,lab_busy())
            common.write_json(run/'GPU_ADMISSION.json',{'decision':decision,'compute_device':'cuda:0','policy':POLICY,
                'samples':samples,'per_process_memory':'UNKNOWN under WDDM; not a sole refusal criterion',
                'shared_project_GPU_lock_held':True,'other_processes_terminated':False})
            if decision!='capacity_allows_coexistence':raise ValueError('CUDA admission: '+decision)
            yield
