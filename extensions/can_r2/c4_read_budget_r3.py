"""Finite I/O window with safe GET-only retries; never retry a mutation."""
import math
import time
from contextvars import ContextVar
from urllib.parse import urlparse
from requests.exceptions import ConnectionError,Timeout
_ACTIVE_WINDOW=ContextVar('can_transport_window',default=None)


def bind_read_budget(original_request,hard_deadline,*,clock=time.time,
                     request_seconds=60.,operation_deadline=None,sleep=time.sleep):
    if not math.isfinite(hard_deadline) or not 0<request_seconds<=180:raise ValueError('Finite transport boundary required')
    if operation_deadline is not None and not math.isfinite(operation_deadline):raise ValueError('Finite operation boundary required')
    def bounded(*args,**kwargs):
        start=clock();active=_ACTIVE_WINDOW.get()
        end=min(start+request_seconds,hard_deadline,operation_deadline if operation_deadline is not None else hard_deadline,
                active if active is not None else hard_deadline)
        # SDK uses _issue_request(endpoint,method=...); requests uses
        # request(method,url). Missing SDK method means GET, as installed.
        method=kwargs.get('method')
        verbs=('GET','POST','PUT','DELETE','PATCH','HEAD','OPTIONS')
        if method is None:
            if args and str(args[0]).upper() in verbs:method=args[0]
            elif len(args)>1 and str(args[1]).upper() in verbs:method=args[1]
            elif str(args[0] if args else kwargs.get('endpoint','')).startswith(('https://','http://')):method='GET'
            else:method='UNKNOWN'
        url=kwargs.get('url') or kwargs.get('endpoint')
        if url is None and args:url=args[1] if str(args[0]).upper() in verbs and len(args)>1 else args[0]
        parsed=urlparse(str(url or ''))
        safe_read=(parsed.hostname=='colab.research.google.com' and parsed.path in ('/tun/m/assignments','/tun/m/ccu-info'))
        # GET /assign is NOT on this list. An HTTP verb alone does not prove
        # an operation is a safe observation.
        attempts=3 if str(method).upper()=='GET' and safe_read and active is None else 1
        previous=kwargs.get('timeout')
        if isinstance(previous,(int,float)):previous=(previous,previous)
        if previous is not None and (not isinstance(previous,tuple) or len(previous)!=2 or any(not isinstance(x,(int,float)) or not math.isfinite(x) or x<=0 for x in previous)):
            raise ValueError('Finite positive caller timeout required')
        for attempt in range(attempts):
            remaining=end-clock()
            if remaining<=0:raise TimeoutError('Original transport/credential/operation deadline exhausted')
            connect=min(20.,remaining/3);read=min(30.,remaining*2/3)
            if previous is not None:connect,read=min(connect,previous[0]),min(read,previous[1])
            call_kwargs=dict(kwargs,timeout=(connect,read))
            token=_ACTIVE_WINDOW.set(end)
            try:return original_request(*args,**call_kwargs)
            except (Timeout,ConnectionError):
                if attempt+1==attempts:raise
            finally:_ACTIVE_WINDOW.reset(token)
            delay=min(.25*(attempt+1),max(0.,end-clock()))
            if delay:sleep(delay)
        raise AssertionError('Unreachable')
    return bounded
