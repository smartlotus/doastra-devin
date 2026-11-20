"""Restore R6's kernel HTTP connect timeout without changing retry semantics."""
from pathlib import Path
from contents_readback_v4 import ReadbackLiveV4
from send_diagnostics_v3 import install_send
import transport


class KernelHTTP:
    def __init__(self,http,url):self.http=http;self.url=url.rstrip('/')+'/api/kernels'
    def request(self,method,url,**kwargs):
        if url==self.url and kwargs.get('timeout')==(5,60):
            kwargs=dict(kwargs,timeout=(10,60))
        return self.http.request(method,url,**kwargs)


class KernelTimeoutLiveV5(ReadbackLiveV4):
    def runtime(self,session):
        from kernel_entry_v3 import open_runtime
        private=Path(self.binding['private_dir'])/'kernel_entry_v5'
        http=transport.plain_session();install_send(http,private/'http_send_diagnostics')
        return open_runtime(session,private,http_session=KernelHTTP(http,session.url))
