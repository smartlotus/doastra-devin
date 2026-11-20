"""Read-only device-capacity admission; no torch or app-name whitelist."""
import subprocess
import time

def evaluate(samples):
    if len(samples)!=3 or any(x['free_mib']<768 for x in samples):raise RuntimeError('Insufficient reliable renderer capacity/headroom')
    if all(x['utilization_pct']>=90 for x in samples):raise RuntimeError('Sustained device pressure; renderer not admitted')
    return dict(status='CAPACITY_ADMITTED_NO_REAL_COEXISTENCE_CLAIM',samples=samples,
        basis='Prior-to-measurement reservation256MiB+512MiBheadroom; not a measured renderer peak; desktop context names do not decide admission')

def check_admission():
    samples=[]
    for _ in range(3):
        r=subprocess.run(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=5)
        lines=r.stdout.strip().splitlines()
        if len(lines)!=1:raise RuntimeError('Single-device telemetry identity not established')
        free,util=[float(v.strip()) for v in lines[0].split(',')]
        samples.append(dict(free_mib=free,utilization_pct=util));time.sleep(.1)
    return evaluate(samples)
