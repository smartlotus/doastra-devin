"""Project-local evidence writes; bounded retries never repeat scientific work.

This is a new utility, not a mutation of any frozen experiment's writer.
"""
import json
import os
from pathlib import Path
import time
import uuid


def write_json(path,value,*,replace=False,timeout_s=1.0,max_attempts=6,sleep=time.sleep,clock=time.monotonic,
               replace_call=os.replace):
    path=Path(path)
    payload=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8')
    if not 0<timeout_s<=5:
        raise ValueError('Evidence replacement retry must be finite and at most5seconds')
    if type(max_attempts) is not int or not 1<=max_attempts<=6:
        raise ValueError('At most6 bounded replacement attempts')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not replace:
        with path.open('xb') as stream:
            stream.write(payload);stream.flush();os.fsync(stream.fileno())
        return dict(attempts=1,retried=False,replace=False)
    # Unique local temp prevents mixing incomplete writes. Failed temps are evidence.
    temp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    started=clock();attempts=0;interval=.01;attempt_log=[]
    while True:
        attempts+=1
        try:
            replace_call(temp,path)
            return dict(attempts=attempts,retried=attempts>1,replace=True,elapsed_s=clock()-started)
        except PermissionError as exc:
            attempt_log.append(dict(attempt=attempts,winerror=getattr(exc,'winerror',None),elapsed_s=clock()-started))
            # Only Windows access/sharing contention is eligible, not arbitrary errors.
            if os.name!='nt' or getattr(exc,'winerror',None) not in (5,32,33):
                raise
            remaining=timeout_s-(clock()-started)
            if remaining<=0 or attempts>=max_attempts:
                error=TimeoutError('Bounded evidence replacement exhausted; temporary evidence retained: '+str(temp))
                error.evidence=dict(temp_path=str(temp),temp_sha256=__import__('hashlib').sha256(temp.read_bytes()).hexdigest(),attempts=attempt_log)
                raise error from exc
            sleep(min(interval,remaining));interval=min(.1,interval*2)
