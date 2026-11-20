"""Process-local verified TLS1.2 for existing SDK commands; no automatic replay.

This wrapper changes neither provider identities nor the wrapped command's
single-write claims, budgets, authorization, or retry policy.
"""
import runpy
import ssl
import sys
import requests
from requests.adapters import HTTPAdapter

class TLS12Adapter(HTTPAdapter):
    def __init__(self):
        self.context=ssl.create_default_context()
        self.context.minimum_version=ssl.TLSVersion.TLSv1_2
        self.context.maximum_version=ssl.TLSVersion.TLSv1_2
        assert self.context.verify_mode==ssl.CERT_REQUIRED and self.context.check_hostname
        super().__init__(max_retries=0)
    def init_poolmanager(self,*args,**kwargs):
        kwargs['ssl_context']=self.context
        return super().init_poolmanager(*args,**kwargs)
    def proxy_manager_for(self,*args,**kwargs):
        kwargs['ssl_context']=self.context
        return super().proxy_manager_for(*args,**kwargs)

def main():
    original_init=requests.Session.__init__
    original_send=requests.Session.send
    def initialize(session,*args,**kwargs):
        original_init(session,*args,**kwargs)
        session.mount('https://',TLS12Adapter())
    def send(session,request,**kwargs):
        if kwargs.get('verify') is False:raise ValueError('TLS_VERIFICATION_REQUIRED')
        kwargs['timeout']=(15,45)
        return original_send(session,request,**kwargs)
    requests.Session.__init__=initialize
    requests.Session.send=send
    module=sys.argv[1]
    if module not in ('research.b2_kaggle_20261026.renewal037.adapter','research.b2_kaggle_20261026.renewal069.root'):raise ValueError('EXPLICIT_B2_ROUTE_ONLY')
    sys.argv=sys.argv[1:]
    runpy.run_module(module,run_name='__main__')

if __name__=='__main__':main()
