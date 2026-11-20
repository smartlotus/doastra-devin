"""Exact-owned Contents readback: bounded ReadTimeout/bad-record recovery."""
import copy,time
from pathlib import Path
from urllib.parse import urlsplit
from contents_readback_v4 import bad_record
from kernel_timeout_v5 import KernelTimeoutLiveV5
from send_diagnostics_v3 import install_send,protected_error
from binding import write
import transport

def retryable(error):
    import requests
    from urllib3.exceptions import ReadTimeoutError
    pending=[error];seen=set()
    while pending:
        item=pending.pop()
        if not isinstance(item,BaseException) or id(item) in seen:continue
        seen.add(id(item))
        if isinstance(item,(requests.exceptions.ReadTimeout,ReadTimeoutError)):return True
        pending.extend([item.__cause__,item.__context__,getattr(item,'reason',None)])
        pending.extend(a for a in item.args if isinstance(a,BaseException))
    return bad_record(error)

class ReadbackHTTP:
    def __init__(self,api,origin,private,sleep=time.sleep):
        self.api=api;self.origin=origin.rstrip('/');self.private=Path(private);self.sleep=sleep
        from scripts.colab_maintenance_20261021.runtime.capture import protect
        self.private.mkdir(parents=True,exist_ok=True);protect(self.private)
    def request(self,method,url,**kwargs):
        eligible=(method.upper()=='GET' and url.startswith(self.origin+'/api/contents/')
                  and urlsplit(url).netloc==urlsplit(self.origin).netloc
                  and kwargs.get('params',{}).get('content')=='1')
        if not eligible:return self.api.request(method,url,**kwargs)
        frozen=copy.deepcopy(kwargs)
        # Preserve connect/TLS policy; give the small readback R6's60s read allowance.
        timeout=frozen.get('timeout',(5,20))
        frozen['timeout']=(timeout[0],60)
        for attempt in range(1,4):
            try:return self.api.request(method,url,**copy.deepcopy(frozen))
            except Exception as exc:
                if not retryable(exc):raise
                proof=protected_error(self.private,'CONTROLLER_ERROR',exc)
                write(self.private/('READBACK_RETRY_'+str(time.time_ns())+'.json'),dict(attempt=attempt,
                      maximum_attempts=3,retry=attempt<3,error=proof,operation='IDENTICAL_CONTENTS_GET',
                      timeout_seconds=list(frozen['timeout']),mutation_replayed=False))
                if attempt==3:raise
                self.sleep(attempt)

class ReadbackLiveV6(KernelTimeoutLiveV5):
    def contents(self,session):
        private=Path(self.binding['private_dir'])/'contents_readback_v6'
        api=transport.plain_session();install_send(api,private/'send')
        return transport.contents(session,http_session=ReadbackHTTP(api,session.url,private))
