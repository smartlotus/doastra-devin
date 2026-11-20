"""File-only Demo1Episode status/monitor and exact existing guard STOP."""
import argparse,hashlib,json
from pathlib import Path
import windows_diag_operator as base
REPORT=base.ROOT/'reports/branch3_can_r2_20261020/can_currentstack_demo1_windows_v1'
BINDING=REPORT/'HOST_BINDING.json'
EXPECTED='db80084e62120dbd6919e43e7cbcb32c37b022227e264daf7fb1aa5163c69ed7'
def run_path():
    if hashlib.sha256(BINDING.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Exact final Demo1Episode binding required')
    b=base.read(BINDING)
    if b['owner_thread']!='01a15680-b37d-7193-9190-f5410765f9a7' or b['scope']!='CAN-CURRENTSTACK-DEMO1-ONE-EPISODE-01':raise ValueError('Wrong Demo1Episode owner/scope')
    p=Path(b['run_dir']).resolve();p.relative_to(REPORT.resolve());return p
base.run_path=run_path
original_snapshot=base.snapshot
def snapshot():
    v=original_snapshot();r=run_path();v['scope']='CurrentStackDemo1:118actions/119obs/2950physics/238dataRGB+2warmup;0training'
    v['release_before_readback']=base.read(r/'RELEASE_BEFORE_INDEPENDENT_READBACK.json')
    v['independent_full_readback']=base.read(r/'INDEPENDENT_FULL_READBACK.json')
    observations=[p for p in r.glob('OBSERVATION_*.json') if p.stem.removeprefix('OBSERVATION_').isdigit()]
    latest=max(observations,key=lambda p:int(p.stem.removeprefix('OBSERVATION_'))) if observations else None
    seen=base.read(latest) if latest else {};seen=seen or {}
    v['episode_prefix']=seen.get('files',{}).get('run/CURRENT_UNIT.json')
    v['planned']=dict(actions=118,observations=119,physics=2950,dataRGB=238,diagnosticRGB=2)
    accepted=base.read(r/'FINAL_ACCEPTANCE.json') or {};v['engineering_episode_admitted']=accepted.get('episode_admitted');v['formal_PH_conversion_qualified_episodes']=0
    v['STOP_semantics']='Ends this finite attempt via original guard; preserve confirmed cloud prefix; unconfirmed work may beUNKNOWN; no native replay/resume'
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
