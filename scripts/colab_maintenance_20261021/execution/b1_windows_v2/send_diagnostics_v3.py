"""Independent failure-point TLS/session evidence; no TLS/proxy/credential changes."""
import hashlib
import json
import os
from pathlib import Path
import ssl
import time
from urllib.parse import urlsplit
from binding import write
from error_evidence import record


def details(error):
    pending=[error];seen=set();result=[]
    while pending:
        item=pending.pop(0)
        if not isinstance(item,BaseException) or id(item) in seen:continue
        seen.add(id(item));attrs={}
        for name in ('errno','strerror','library','reason','verify_code','verify_message'):
            value=getattr(item,name,None)
            if value is not None:attrs[name]=str(value)
            if isinstance(value,BaseException):pending.append(value)
        result.append(dict(type=type(item).__name__,message=str(item),SSL_attributes_private=attrs))
        pending += [item.__cause__,item.__context__]+[v for v in item.args if isinstance(v,BaseException)]
    return result


def protected_error(private,label,error):
    value=record(private,label,error);folder=Path(value['private_exception']['directory'])
    write(folder/'TLS_CHAIN_AND_SEND_PRIVATE.json',dict(chain=details(error),
        send_context=getattr(error,'_diagnostic_send_context',None)))
    value['private_exception']['TLS_context_sha256']=hashlib.sha256((folder/'TLS_CHAIN_AND_SEND_PRIVATE.json').read_bytes()).hexdigest()
    return value


def install_send(session,private):
    if not hasattr(session,'send'):return False
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    private=Path(private);private.mkdir(parents=True,exist_ok=True);protect(private)
    original=session.send
    def observed(request,**kwargs):
        import requests,urllib3,certifi
        proxies=kwargs.get('proxies') or {};value=json.dumps(proxies,sort_keys=True,default=str)
        context=dict(session_class=type(session).__name__,session_id=id(session),adapter_id=id(session.get_adapter(request.url)),
            method=request.method,origin_category='COLAB_ACCOUNT' if urlsplit(request.url).hostname=='colab.research.google.com' else 'OTHER_HTTPS',
            proxy_category='LOOPBACK' if proxies and all(urlsplit(str(v)).hostname in ('127.0.0.1','localhost','::1') for v in proxies.values() if v) else 'OTHER_OR_NONE',
            proxy_fingerprint=hashlib.sha256(value.encode()).hexdigest(),verify=kwargs.get('verify',True),
            requests=requests.__version__,urllib3=urllib3.__version__,certifi=certifi.__version__,OpenSSL=ssl.OPENSSL_VERSION,
            configured_proxy_CA_env_keys=[k for k in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','NO_PROXY','REQUESTS_CA_BUNDLE','CURL_CA_BUNDLE','SSL_CERT_FILE','SSL_CERT_DIR') if os.environ.get(k)],epoch=time.time())
        # CA path strings and all transport context remain private.
        try:return original(request,**kwargs)
        except BaseException as exc:
            exc._diagnostic_send_context=context
            proof=protected_error(private,'CONTROLLER_ERROR',exc)
            write(private/('SEND_FAILURE_'+str(time.time_ns())+'.json'),dict(error_type=type(exc).__name__,private_proof=proof))
            raise
    session.send=observed;return True
