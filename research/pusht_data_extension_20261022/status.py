"""Read-only display; explicit pause writes only this scope's boundary request."""
import json
from pathlib import Path
import sys
import time
from .sdk import LOCAL,REPORT,PLAN


def snapshot():
    result={'task':'PUSHT-DATA-EXT32','observed_wall':time.time()}
    for key,path in [('owner',LOCAL/'OWNER.json'),('allocation',LOCAL/'ALLOCATION.json'),
                     ('state',REPORT/'STATE.json'),('result',REPORT/'RESULT.json'),('exit',REPORT/'CONTROLLER_EXIT.json')]:
        try:result[key]=json.loads(path.read_text(encoding='utf8'))
        except FileNotFoundError:result[key]='NOT_RECORDED'
        except (OSError,ValueError):result[key]='OBSERVATION_UNAVAILABLE'
    return result


def main():
    if '--pause' in sys.argv:
        if not (LOCAL/'OWNER.json').exists() or (REPORT/'CONTROLLER_EXIT.json').exists():
            print('No active local scope to pause; closed attempts are not reopened.');return
        contract=json.loads((PLAN/'EXECUTION_CONTRACT.json').read_text())
        path=LOCAL/'STOP_REQUEST'
        if not path.exists():path.write_text(json.dumps(dict(contract_id=contract['contract_id'],requested_wall=time.time(),mode='SAFE_ROOT_BOUNDARY')))
        print('Pause requested at the existing root boundary; this is not an immediate completion receipt.');return
    if '--watch' not in sys.argv:print(json.dumps(snapshot(),indent=2));return
    import msvcrt
    print('READ ONLY: Q/Esc closes the display. Use the separate Pause BAT to request a safe stop.')
    while True:
        print(json.dumps(snapshot()),flush=True);until=time.monotonic()+10
        while time.monotonic()<until:
            if msvcrt.kbhit():
                key=msvcrt.getwch()
                if key in ('\x00','\xe0'):msvcrt.getwch()
                elif key.lower()=='q' or key=='\x1b':return
            time.sleep(.1)


if __name__=='__main__':main()
