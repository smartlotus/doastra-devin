"""Read existing local receipts only; viewing never controls a VM or worker."""
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[2]
LOCAL=ROOT/'.runtime/pusht_fresh_restore_20261022/attempt001'
REPORT=ROOT/'reports/pusht_fresh_restore_20261022/attempt001'


def snapshot():
    result={'task':'PUSHT-MIN-FRESH-RESTORE','observer':'LOCAL_READ_ONLY','time':time.time()}
    for name,path in [('allocation',LOCAL/'ALLOCATION.json'),('phase',REPORT/'STATE.json'),
                      ('result',REPORT/'FINAL.json'),('release',LOCAL/'RELEASE.json'),
                      ('acceptance',REPORT/'FINAL_ACCEPTANCE.json')]:
        try:result[name]=json.loads(path.read_text(encoding='utf8'))
        except FileNotFoundError:result[name]='NOT_YET_RECORDED'
        except (ValueError,OSError):result[name]='OBSERVATION_UNAVAILABLE'
    return result


def main():
    import sys
    if '--watch' not in sys.argv:
        print(json.dumps(snapshot(),indent=2));return
    import msvcrt
    print('READ ONLY. Q/Esc closes this display; it never stops the experiment.')
    while True:
        print(json.dumps(snapshot()),flush=True)
        until=time.monotonic()+10
        while time.monotonic()<until:
            if msvcrt.kbhit():
                key=msvcrt.getwch()
                if key in ('\x00','\xe0'):
                    msvcrt.getwch()  # Consume the arrow/function scan code.
                elif key.lower()=='q' or key=='\x1b':return
            time.sleep(.1)


if __name__=='__main__':
    main()
