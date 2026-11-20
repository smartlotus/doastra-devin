"""Task-scoped manual controls and read-only monitoring for PushT collection."""
from pathlib import Path
from collections import Counter
import argparse
import json
import os
import subprocess
import time
import re

ROOT=Path(__file__).resolve().parents[2]
LOCAL=ROOT/'.runtime/pusht_round2_20261020_v1/control'
SESSION='pusht-mainline-collect-cpu-20261020'
REMOTE='/content/drive/MyDrive/doastra_round2/mainline_pusht/cohort_a9136da136ec8dea/collection'
ENTRY=ROOT/'scripts/colab_cli_20261020/Colab_CLI.ps1'


def cli(*args,timeout=90):
    result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ENTRY),*args],
            cwd=ROOT,capture_output=True,text=True,encoding='utf8',errors='replace',timeout=timeout)
    if result.returncode:
        message=re.sub(r'(?i)(colab-runtime-proxy-token|access_token|refresh_token)=([^&\s\"\'<>]+)',
                       lambda m:m.group(1)+'=[REDACTED]',result.stdout+result.stderr)
        raise RuntimeError(message[-2000:])
    return result.stdout


def status():
    LOCAL.mkdir(parents=True,exist_ok=True)
    target=LOCAL/'STATUS_VIEW.json'
    transport='OFFICIAL_CLI_CONTENTS_API'
    try:cli('download','-s',SESSION,REMOTE+'/STATE.json',target.relative_to(ROOT).as_posix())
    except RuntimeError as exc:
        if not any(term in str(exc) for term in ('NameResolutionError','Failed to resolve','Connection broken','IncompleteRead')):raise
        from read_collection_status import download_status
        download_status(target)
        transport='READ_ONLY_OWN_JUPYTER_FILES_FALLBACK_AFTER_LOCAL_DNS_OR_CONTENTS_FAILURE'
    state=json.loads(target.read_text(encoding='utf-8-sig'))
    rows=state.get('rows',[])
    return dict(session=SESSION,status=state['status'],committed=len(rows),registered=128,
                qualified_by_condition=dict(Counter(r['condition'] for r in rows if r['status']=='QUALIFIED')),
                outcomes=dict(Counter(r['status'] for r in rows)),
                active_wall_s=state.get('active_wall_s'),raw_bytes=state.get('raw_bytes'),
                formal_updates=0,transport=transport,observed_local=time.strftime('%Y-%m-%d %H:%M:%S'))


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['status','monitor','pause','start','resume']);a=p.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    if a.mode=='pause':
        marker=LOCAL/'STOP_REQUEST';marker.write_bytes(b'')
        print(cli('upload','-s',SESSION,marker.relative_to(ROOT).as_posix(),REMOTE+'/STOP'))
        print('Pause requested at the next complete episode boundary. It is not yet PAUSED.');return
    if a.mode in {'start','resume'}:
        args=['exec','-s',SESSION,'--timeout','25000','--env','PUSHT_COLLECT_RESUME='+('1' if a.mode=='resume' else '0'),
              '-f','scripts/colab_cli_20261020/cloud_collect_mainline.py']
        # Stream the real CLI output; closing this local client does not delete
        # the VM. Loss of the VM itself is handled as native UNKNOWN, never replay.
        result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ENTRY),*args],cwd=ROOT)
        raise SystemExit(result.returncode)
    if a.mode=='status':print(json.dumps(status(),indent=2));return
    print('READ ONLY: Q closes this monitor only. No keyboard key pauses or resumes research.')
    while True:
        try: print(json.dumps(status(),indent=2))
        except Exception as exc:print('Observation unavailable; this does not establish worker failure:',exc)
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            if os.name=='nt':
                import msvcrt
                if msvcrt.kbhit():
                    key=msvcrt.getwch()
                    if key in ('\x00','\xe0'):
                        msvcrt.getwch()
                    elif key.lower()=='q' or key=='\x1b':return
            time.sleep(.2)


if __name__=='__main__':main()
