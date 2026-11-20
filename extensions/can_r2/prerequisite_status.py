"""Read-only local evidence view; never allocates, imports simulation or resumes."""
from pathlib import Path
import argparse
import json
import time

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/branch3_can_r2_20261020/c1_prerequisite_c_v1'


def snapshot(report=None):
    report=Path(report) if report is not None else REPORT
    result=dict(observed_epoch=time.time(),scope='Can C1 prerequisite C',read_only=True)
    for name in ('CONTRACT_DRAFT.json','RESOURCE_AUTHORIZATION.json','CPU_BINDING.json','LOCAL_RUNTIME_STATUS.json','FINAL_ACCEPTANCE.json','RELEASE_COMMAND.json','POST_RELEASE_INVENTORY.json'):
        p=report/name
        if p.exists():
            value=json.loads(p.read_text(encoding='utf-8-sig'))
            result[name]=value if name not in ('CONTRACT_DRAFT.json',) else {key:value.get(key) for key in ('status','success','controls','teacher_controls','free_replay_controls','student','action_alignment')}
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--monitor',action='store_true');parser.add_argument('--repair-v2',action='store_true');args=parser.parse_args()
    report=ROOT/'reports/branch3_can_r2_20261020/c1_prerequisite_c_v2' if args.repair_v2 else REPORT
    if not args.monitor:print(json.dumps(snapshot(report),ensure_ascii=False,indent=2));return
    import msvcrt
    while True:
        data=snapshot(report)
        print('\033[2J\033[H'+json.dumps(data,ensure_ascii=False,indent=2)+'\nQ/Esc closes observation only; controls are disabled.',flush=True)
        end=time.monotonic()+3
        while time.monotonic()<end:
            if msvcrt.kbhit():
                key=msvcrt.getwch()
                if key in ('\x00','\xe0'):msvcrt.getwch()
                elif key.lower()=='q' or key=='\x1b':return
            time.sleep(.05)


if __name__=='__main__':main()
