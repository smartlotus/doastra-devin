"""Read-only local mirror of the exact new diagnostic; Q/Esc only closes UI."""
from pathlib import Path
import argparse
import json
import time

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'reports/branch3_can_r2_20261020/construction_crash_diagnostic_v1'


def snapshot():
    def read(name):
        p=R/name
        if not p.exists():return None
        try:return json.loads(p.read_text(encoding='utf-8-sig'))
        except json.JSONDecodeError:return dict(status='READ_INCOMPLETE_RECHECK_SAME_FILE')
    view=read('LOCAL_RUNTIME_STATUS.json') or {};meta=view.get('metadata',{})
    c=read('CPU_PREPARATION_CONTRACT.json') or read('CONTRACT_CANDIDATE_R3.json') or read('CONTRACT_CANDIDATE_R2.json') or read('CONTRACT_CANDIDATE_R1.json') or {}
    return dict(scope='Can construction differential diagnostic A/B/C',read_only=True,observed_local_epoch=time.time(),
                contract_status=c.get('status'),resource_grant=read('RESOURCE_GRANT.json'),cpu=read('CPU_BINDING.json'),
                cloud_observed_epoch=view.get('observed_epoch'),environment=meta.get('ENVIRONMENT_RESTORED.json',{}).get('status','NOT_OBSERVED'),
                conditions=[dict(mode=m,result=meta.get('CONDITION_'+m+'.json',{}).get('status','NOT_OBSERVED'),exit=meta.get('condition_'+m+'_EXIT.json'),drive=meta.get('condition_'+m+'_DRIVE_RECEIPT.json',{}).get('status','NOT_OBSERVED')) for m in ['A','B','C']],
                last_phase=view.get('last_phase'),observation_errors=view.get('errors',0),final_raw=read('RAW_FINAL_VERIFICATION.json'),
                final_outcome=meta.get('SUPERVISOR_RESULT.json',{}).get('outcome',{}).get('status'),release=read('RELEASE_COMMAND.json'),inventory=read('POST_RELEASE_INVENTORY.json'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--monitor',action='store_true');a=p.parse_args()
    if not a.monitor:print(json.dumps(snapshot(),indent=2));return
    import msvcrt
    while True:
        print('\033[2J\033[H'+json.dumps(snapshot(),indent=2)+'\nQ/Esc closes observation only.',flush=True)
        end=time.monotonic()+2
        while time.monotonic()<end:
            if msvcrt.kbhit():
                key=msvcrt.getwch()
                if key in ('\x00','\xe0'):msvcrt.getwch()
                elif key.lower()=='q' or key=='\x1b':return
            time.sleep(.05)


if __name__=='__main__':main()
