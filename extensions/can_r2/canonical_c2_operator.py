"""File-only C2 status/monitor and exact existing guard STOP."""
import argparse,hashlib,json
from pathlib import Path
import windows_diag_operator as base
REPORT=base.ROOT/'reports/branch3_can_r2_20261020/can_canonical_legacy_c2_windows'
BINDING=REPORT/'HOST_BINDING.json'
EXPECTED='38765906ce7ada9e43d7e2fc6023098aac6a544f0edf961f4870a4634e90da8c'
def run_path():
    if hashlib.sha256(BINDING.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Exact final C2 binding required')
    b=base.read(BINDING)
    if b['owner_thread']!='01a15680-b37d-7193-9190-f5410765f9a7' or b['scope']!='CAN-CANONICAL-LEGACY-C2':raise ValueError('Wrong C2 owner/scope')
    p=Path(b['run_dir']).resolve();p.relative_to(REPORT.resolve());return p
base.run_path=run_path
original_snapshot=base.snapshot
def snapshot():
    v=original_snapshot();r=run_path();v['scope']='New legacyhybrid canonical diagnostic,4reset/1control25physics/8+8reads;0training'
    v['release_before_readback']=base.read(r/'RELEASE_BEFORE_INDEPENDENT_READBACK.json')
    v['independent_full_readback']=base.read(r/'INDEPENDENT_FULL_READBACK.json')
    return v
base.snapshot=snapshot
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['status','monitor','stop']);a=p.parse_args()
    if a.operation=='status':print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
    elif a.operation=='monitor':base.monitor()
    else:
        r=run_path();receipts=[base.read(r/'GUARD_CLOSEOUT_RESULT.json') or {},base.read(r/'RELEASE_BEFORE_INDEPENDENT_READBACK.json') or {}]
        released=any(v.get('status')=='RELEASE_CONFIRMED' or v.get('release',{}).get('status')=='RELEASE_CONFIRMED' for v in receipts)
        if released:print('Exact CPU already released; no STOP file written. Read-only evidence checks may continue.')
        else:base.stop()
