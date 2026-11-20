"""Bounded read-only observer; never launches, restarts or changes a kernel."""
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

REF='lotus30/doastra-b1-remaining-cross-process-qual001'
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/b1_remaining_kaggle_20261025'

def main():
    submission=json.loads((REPORT/'QUALIFICATION_SUBMISSION_001.json').read_text())
    if submission['kernelId']!=140710099 or submission['versionNumber']!=1 or submission['ref']!='/code/'+REF:
        raise ValueError('Unexpected screen identity')
    with (REPORT/'QUALIFICATION_OBSERVER_001.jsonl').open('x',encoding='utf-8') as log:
        started=time.monotonic();delay=30
        while time.monotonic()-started<2700:
            code="from research.kaggle_adapter_20261024.account import authenticated_api; import json; print(json.dumps(authenticated_api().kernels_status("+repr(REF)+").to_dict()))"
            row={'observed_utc':datetime.now(timezone.utc).isoformat(),'kernel_id':140710099,'version':1}
            try:
                result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,timeout=60)
                if result.returncode:row['observation']='QUERY_FAILED_NOT_TERMINAL'
                else:row['provider']=json.loads(result.stdout)
            except (subprocess.TimeoutExpired,json.JSONDecodeError):row['observation']='QUERY_UNKNOWN_NOT_TERMINAL'
            log.write(json.dumps(row)+'\n');log.flush()
            status=str(row.get('provider',{}).get('status','')).upper()
            if status in ('COMPLETE','ERROR','CANCELLED','CANCELED'):
                (REPORT/'QUALIFICATION_TERMINAL_STATUS_001.json').write_text(json.dumps(row,indent=2))
                destination=REPORT/'qualification_output001'
                code="from research.kaggle_adapter_20261024.account import authenticated_api; api=authenticated_api(); api.kernels_output("+repr(REF)+",path="+repr(str(destination))+",file_pattern=r'(?i)(continuous|restored)[.]tar$|[.]json$|[.]log$',quiet=True)"
                try:
                    result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,timeout=600)
                    download={'returncode':result.returncode,'status':'DOWNLOAD_RETURNED_NOT_ACCEPTANCE'}
                except subprocess.TimeoutExpired:download={'status':'DOWNLOAD_TIMEOUT_PRESERVE_PARTIAL'}
                (REPORT/'QUALIFICATION_DOWNLOAD_001.json').write_text(json.dumps(download,indent=2))
                return
            time.sleep(delay);delay=min(120,delay*2)
        log.write(json.dumps({'status':'OBSERVATION_WINDOW_ENDED_KERNEL_STATE_UNKNOWN_NO_REPLAY'})+'\n')

if __name__=='__main__':main()
