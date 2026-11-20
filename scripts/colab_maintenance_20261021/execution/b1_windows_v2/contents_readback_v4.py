"""Bounded replay of the identical Contents GET after a TLS bad-record failure."""
import copy
import ssl
import time
from pathlib import Path
from urllib.parse import urlsplit
from oauth_evidence_v4 import OAuthEvidenceLiveV4
from send_diagnostics_v3 import install_send,protected_error
from binding import write
import transport


def bad_record(error):
    import requests
    pending=[error];seen=set()
    while pending:
        item=pending.pop()
        if not isinstance(item,BaseException) or id(item) in seen:continue
        seen.add(id(item))
        if isinstance(item,(requests.exceptions.SSLError,ssl.SSLError)) and 'DECRYPTION_FAILED_OR_BAD_RECORD_MAC' in str(item):return True
        pending += [item.__cause__,item.__context__]+[a for a in item.args if isinstance(a,BaseException)]
        pending.append(getattr(item,'reason',None))
    return False


class ReadbackHTTP:
    def __init__(self,api,origin,private,sleep=time.sleep):
        self.api=api;self.origin=origin.rstrip('/');self.private=Path(private);self.sleep=sleep
        from scripts.colab_maintenance_20261021.runtime.capture import protect
        self.private.mkdir(parents=True,exist_ok=True);protect(self.private)
    def request(self,method,url,**kwargs):
        # Upload/DELETE and all non-Contents requests use exactly one original call.
        eligible=(method.upper()=='GET' and url.startswith(self.origin+'/api/contents/')
                  and urlsplit(url).netloc==urlsplit(self.origin).netloc
                  and kwargs.get('params',{}).get('content')=='1')
        if not eligible:return self.api.request(method,url,**kwargs)
        frozen=copy.deepcopy(kwargs)
        for attempt in range(1,4):
            try:return self.api.request(method,url,**copy.deepcopy(frozen))
            except Exception as exc:
                if not bad_record(exc):raise
                proof=protected_error(self.private,'CONTROLLER_ERROR',exc)
                write(self.private/('READBACK_RETRY_'+str(time.time_ns())+'.json'),
                      dict(attempt=attempt,maximum_attempts=3,retry=attempt<3,error=proof,
                           operation='IDENTICAL_CONTENTS_GET',mutation_replayed=False))
                if attempt==3:raise
                self.sleep(attempt)


class ReadbackLiveV4(OAuthEvidenceLiveV4):
    def contents(self,session):
        private=Path(self.binding['private_dir'])/'contents_readback_v4'
        api=transport.plain_session();install_send(api,private/'send')
        return transport.contents(session,http_session=ReadbackHTTP(api,session.url,private))
