"""Resume the original scientific worker only after actual runtime preparation.

No allocation, credential export/refresh, installation, or qualification replay.
The existing provider controller supplies its original lease/renewal context.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time

def read(p): return json.loads(Path(p).read_bytes())
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''): h.update(b)
    return h.hexdigest()

def preflight(root, runtime=False):
    root = Path(root)
    errors = []
    manifest = read(root/'CONTINUATION_MANIFEST.json')
    for name, row in manifest['files'].items():
        path = root/name
        if not path.is_file() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            errors.append('packet member changed: '+name)
    b = read(root/'runs/cloud/BUDGET.json')
    if (b['status'], b['phase'], b['step'], b['pending'], b['session_open']) != ('PAUSED','base',0,None,False):
        errors.append('not the exact original clean pause')
    for name in ('STOP', 'runs/cloud/STOP', 'runs/cloud/owner.json'):
        if (root/name).exists(): errors.append('control/owner must be reconciled by original controller: '+name)
    missing = [r['path'] for r in read(root/'INPUT_MANIFEST.json') if not (root/r['path']).is_file()]
    if runtime:
        errors.extend('missing frozen input: '+name for name in missing)
        for row in read(root/'INPUT_MANIFEST.json'):
            path = root/row['path']
            if path.is_file() and (path.stat().st_size != row['bytes'] or sha(path) != row['sha256']):
                errors.append('frozen input mismatch: '+row['path'])
        for name in ('LEASE.json','COST_GUARD.json','HOST_CONTEXT.json','RENEWAL_CONFIG.json','.private/access.json','SYNC_STATUS.json'):
            if not (root/name).is_file(): errors.append('missing original runtime interface: '+name)
        if not errors:
            lease=read(root/'LEASE.json'); guard=read(root/'COST_GUARD.json')
            if time.time()+300 >= lease['stop_new_work_at'] or time.time()+480 >= lease['hard_deadline']:
                errors.append('no current episode plus persistence reserve')
            if not guard['continue_work'] or guard.get('explicit_provider_balance_exhausted'):
                errors.append('provider admission closed')
            if read(root/'.private/access.json')['expires_at_epoch'] < time.time()+600:
                errors.append('shared ShortAuth renewal required')
            if read(root/'SYNC_STATUS.json').get('pending'):
                errors.append('unconfirmed provider generation')
        expected=read(root/'ENVIRONMENT.json')
        for name, version in expected['versions'].items():
            try: actual=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: actual=None
            if actual != version: errors.append('environment version mismatch: '+name)
        if sys.version.split()[0] != expected['python'].split()[0]: errors.append('Python version mismatch')
        if not errors:
            import torch
            if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name() or not torch.cuda.is_bf16_supported(including_emulation=False):
                errors.append('original L4/native BF16 required')
    return {'pass': not errors, 'errors': errors, 'missing_input_count':len(missing),
            'packet_integrity_only':not runtime, 'gpu_restore_verified':False,
            'used':b['used'], 'spent_s':b['spent_s']}

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--runtime',action='store_true');p.add_argument('--execute',action='store_true')
    args=p.parse_args();root=Path(__file__).resolve().parent
    result=preflight(root,args.runtime or args.execute);print(json.dumps(result,indent=2),flush=True)
    if not result['pass']:raise SystemExit(2)
    if args.execute:
        os.environ['MUJOCO_GL']='egl';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        sys.path.insert(0,str(root));os.chdir(root)
        from research.smolvla_cloud.worker import run
        run(resume=True)
