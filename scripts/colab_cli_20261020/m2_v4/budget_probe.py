"""At most two identical read-only queries inside one45s Linux budget."""
from pathlib import Path
from decimal import Decimal
import json
import math
import os
import re
import signal
import subprocess
import sys
import time

from .m2_common import ROOT,LOCAL,REPORT,PRECISION,write,require


def safe_text(value):
    value=re.sub(r'https?://[^\s\"\']+','[URL_REDACTED]',value)
    return re.sub(r'(?i)(access_token|refresh_token|client_secret|authorization)[\"\s:=]+[^\s,}\"]+',
                  r'\1=[REDACTED]',value)[-3000:]


def valid_sample(value,now):
    require(value.get('status')=='EXACT_OFFICIAL_BUDGET_SAMPLE'
            and value.get('precision_source')==PRECISION,'Invalid precision/status')
    require(type(value.get('sample_epoch')) in (int,float)
            and math.isfinite(value['sample_epoch']) and 0<=now-value['sample_epoch']<=60,'Expired/future sample')
    for key in ('balance','account_total_rate_cu_hour'):
        number=value.get(key)
        require(type(number) in (int,float) and math.isfinite(number) and number>=0,'Invalid raw money field')
    return value  # Credit/cap are policy decisions, never reasons to retry/pick another value.


def probe(command,folder,trace_path,clock=time.monotonic,epoch=time.time,popen=subprocess.Popen):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    started=clock();end=started+38;records=[]  # Leave host/cleanup headroom inside45s.
    for attempt in range(2):
        remaining=end-clock()-2.5
        if remaining<=0:break
        before=epoch();out=folder/('stdout-'+str(attempt)+'.txt');err=folder/('stderr-'+str(attempt)+'.txt')
        code=None;failure=None;value=None
        with out.open('xb') as stdout,err.open('xb') as stderr:
            child=popen(command,stdout=stdout,stderr=stderr,start_new_session=True)
            try:code=child.wait(timeout=min(20,remaining))
            except BaseException as exc:
                failure=type(exc).__name__
                if child.poll() is None and os.getpgid(child.pid)==child.pid:os.killpg(child.pid,signal.SIGKILL)
                try:child.wait(timeout=2)
                except subprocess.TimeoutExpired:failure='OWNED_READ_STOP_UNCONFIRMED'
        after=epoch();stdout_text=out.read_text(errors='replace');stderr_text=err.read_text(errors='replace')
        try:value=json.loads(stdout_text)
        except (ValueError,TypeError):pass
        record=dict(attempt=attempt+1,sampler_before_epoch=before,sampler_after_epoch=after,exit_code=code,
            error_type=failure,source='IDENTICAL_READ_ONLY_OFFICIAL_BUDGET_COMMAND',safe_stdout=safe_text(stdout_text),
            safe_stderr=safe_text(stderr_text),raw_sample={k:value.get(k) for k in
                ['status','precision_source','balance','account_total_rate_cu_hour','sample_epoch']}
                if isinstance(value,dict) and value.get('precision_source')==PRECISION else None)
        records.append(record)
        # Save actual output/exit/times BEFORE semantic or financial decisions.
        write(trace_path,dict(attempts=records,total_attempt_limit=2,total_seconds_limit=45,
                             linux_probe_limit=38,observed_probe_seconds=clock()-started),replace=True)
        if code==0 and failure is None:
            try:
                require(clock()<=end,'Read-only query shared deadline exhausted')
                return valid_sample(value,after)
            except (ValueError,TypeError,AttributeError):pass
        if failure=='OWNED_READ_STOP_UNCONFIRMED':break
        if attempt==0 and clock()<end-2.5:time.sleep(.25)
    raise RuntimeError('BUDGET_OBSERVATION_UNAVAILABLE_AFTER_BOUNDED_TWO_READS')


def main():
    require(sys.platform=='linux','Bounded budget probe runs in local WSL')
    nonce=sys.argv[1]
    require(re.fullmatch(r'[0-9]+',nonce) is not None,'Unsafe budget request ID')
    command=[sys.executable,'-u','-B','-m','scripts.colab_cli_20261020.m2_v4.m2_cli','budget-json']
    value=probe(command,LOCAL/'private/budget_reads'/nonce,REPORT/'budget_reads'/(nonce+'.json'))
    print(json.dumps(value))


if __name__=='__main__':main()
