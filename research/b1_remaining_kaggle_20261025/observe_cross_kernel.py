"""Bounded observer, no writes to kernel and no resubmission."""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from .accept_cross_kernel import ROOT,REPORT,SLUG,KERNEL_ID
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read


def main():
    submitted=read(REPORT/'CROSS_KERNEL_SUBMISSION_001.json')
    if (submitted['kernelId'],submitted['versionNumber'],submitted['ref'])!=(KERNEL_ID,1,'/code/'+SLUG):
        raise ValueError('Exact original submission required')
    started=time.monotonic();delay=30
    with (REPORT/'CROSS_KERNEL_OBSERVER_001.jsonl').open('x',encoding='utf-8') as log:
        while time.monotonic()-started<2700:
            code="from research.kaggle_adapter_20261024.account import authenticated_api; import json; print(json.dumps(authenticated_api().kernels_status("+repr(SLUG)+").to_dict()))"
            row=dict(observed_utc=datetime.now(timezone.utc).isoformat(),kernel_id=KERNEL_ID,version=1)
            try:
                r=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,timeout=60)
                if r.returncode:row['observation']='QUERY_FAILED_NOT_TERMINAL'
                else:row['provider']=json.loads(r.stdout)
            except (subprocess.TimeoutExpired,json.JSONDecodeError):row['observation']='QUERY_UNKNOWN_NOT_TERMINAL'
            log.write(json.dumps(row)+'\n');log.flush()
            status=str(row.get('provider',{}).get('status','')).upper()
            if status in ('COMPLETE','ERROR','CANCELLED','CANCELED'):
                atomic(REPORT/'CROSS_KERNEL_TERMINAL_001.json',row)
                destination=REPORT/'cross_kernel_output001'
                code="from research.kaggle_adapter_20261024.account import authenticated_api; authenticated_api().kernels_output("+repr(SLUG)+",path="+repr(str(destination))+",file_pattern=r'RESULTS[.]tar$|ARCHIVE[.]json$|[.]log$',quiet=True)"
                try:
                    r=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,timeout=600)
                    result=dict(returncode=r.returncode,status='DOWNLOAD_RETURNED_NOT_ACCEPTANCE')
                except subprocess.TimeoutExpired:result=dict(status='DOWNLOAD_TIMEOUT_PRESERVE_PARTIAL')
                atomic(REPORT/'CROSS_KERNEL_DOWNLOAD_001.json',result)
                return
            time.sleep(delay);delay=min(120,delay*2)
        log.write(json.dumps(dict(status='OBSERVATION_ENDED_KERNEL_STATE_UNKNOWN_NO_REPLAY'))+'\n')


if __name__=='__main__':main()
