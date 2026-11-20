"""File-only GripperTail status/monitor and exact existing guard STOP."""
import argparse,hashlib,json
from pathlib import Path
import windows_diag_operator as base
REPORT=base.ROOT/'reports/branch3_can_r2_20261020/can_gripper_tail_windows_v1'
BINDING=REPORT/'HOST_BINDING_R6_AUTH_REQUEST_20261023.json'
EXPECTED='c1fb3613a4204ed723017599f41898cb433959b295c5171c62fff9725b246b62'
def run_path():
    if hashlib.sha256(BINDING.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Exact final GripperTail binding required')
    b=base.read(BINDING)
    if b['owner_thread']!='01a15680-b37d-7193-9190-f5410765f9a7' or b['scope']!='CAN-GRIPPER-TAIL-V1':raise ValueError('Wrong GripperTail owner/scope')
    p=Path(b['run_dir']).resolve();p.relative_to(REPORT.resolve());return p
base.run_path=run_path
original_snapshot=base.snapshot
def snapshot():
    v=original_snapshot();r=run_path();v['scope']='GripperTail:2controls50physics/4starts/14RGB/8+8reads;0episode0training'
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
