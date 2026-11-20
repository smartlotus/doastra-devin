"""V3 process route: select existing loopback proxy or DIRECT once; no fallback."""
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit,quote
from urllib.request import getproxies


_UNSET=object()
_SELECTED=_UNSET
ROUTE_POLICY='EXISTING_LOOPBACK_OR_EXPLICIT_DIRECT_ONCE'
CONNECT_SECONDS=10

def bounded_timeout(value=(5,20)):
    # Match S's qualified TLS handshake bound; preserve each caller's read bound.
    return (CONNECT_SECONDS,value[1] if isinstance(value,(tuple,list)) else value)

def route():
    global _SELECTED
    if _SELECTED is not _UNSET:return _SELECTED
    values=getproxies();value=values.get('https') or values.get('http')
    if not value:_SELECTED=None;return None
    if '://' not in value:value='http://'+value
    parsed=urlsplit(value)
    if parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost','::1') or parsed.port is None:
        raise ValueError('Only an existing local HTTP proxy is supported')
    _SELECTED=value;return value

def route_label():return route() or 'DIRECT'

def websocket_options():
    selected=route()
    if selected is None:return dict(http_no_proxy=['*'])
    proxy=urlsplit(selected)
    return dict(http_proxy_host=proxy.hostname,http_proxy_port=proxy.port,proxy_type='http',http_no_proxy=[])


def plain_session(proxy=None):
    import requests
    selected=proxy or route();session=requests.Session();session.trust_env=False
    if selected:session.proxies.update(http=selected,https=selected)
    original=session.request
    def bounded(*args,**kwargs):
        kwargs['timeout']=bounded_timeout(kwargs.get('timeout',(5,20)));kwargs.setdefault('proxies',dict(session.proxies))
        return original(*args,**kwargs)
    session.request=bounded;return session


def account(credential_path,http_session=None,allow_post=False):
    from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import make_client
    if http_session is None:
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import AuthorizedSession,Request
        credentials=Credentials.from_authorized_user_info(json.loads(Path(credential_path).read_text(encoding='utf-8-sig')))
        refresh=plain_session();http_session=AuthorizedSession(credentials,auth_request=Request(session=refresh),
            refresh_timeout=20,max_refresh_attempts=0)
        http_session.trust_env=False
        original=http_session.request;proxy=route()
        def bounded(*args,**kwargs):
            kwargs['timeout']=bounded_timeout(kwargs.get('timeout',(5,20)));kwargs.setdefault('proxies',{'http':proxy,'https':proxy} if proxy else {})
            return original(*args,**kwargs)
        http_session.request=bounded
    return make_client(http_session=http_session,allow_post=allow_post)


def contents(session,http_session=None):
    from colab_cli.contents import ContentsClient
    api=http_session or plain_session();client=ContentsClient(session)
    def request(method,path,params=None,json_data=None):
        query={'authuser':'0','colab-runtime-proxy-token':session.token};query.update(params or {})
        response=None
        try:
            response=api.request(method,session.url.rstrip('/')+'/api/contents/'+quote(path.strip('/'),safe='/'),
                params=query,json=json_data,timeout=(10,60 if method.upper()=='PUT' else 20))
            if response.status_code==404:raise FileNotFoundError(path)
            response.raise_for_status()
            return None if method=='DELETE' else response.json()
        except FileNotFoundError:raise
        except Exception as exc:raise RuntimeError('Owned Contents '+method+' failed: '+type(exc).__name__) from None
        finally:
            if response is not None:response.close()
    client._request=request
    return client


def runtime(session,http_session=None,ws_module=None,runtime_class=None,kernel_id=None):
    """Only this consumer process's SDK modules route; no environment/registry edits."""
    from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk
    load_sdk()
    import requests
    import jupyter_kernel_client.manager as manager
    import jupyter_kernel_client.wsclient as wsclient
    from binding import ROOT
    expected=ROOT/'.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages/jupyter_kernel_client'
    if Path(manager.__file__).resolve()!=expected/'manager.py' or Path(wsclient.__file__).resolve()!=expected/'wsclient.py':
        raise ValueError('Installed SDK Jupyter implementation differs; mixed ambient dependency refused')
    from colab_cli.runtime import ColabRuntime
    http=http_session or plain_session();ws_options=websocket_options()
    kernel_create=dict(attempted=0)
    def routed_http(method,*args,**kwargs):
        if method.upper()=='POST' and args and urlsplit(str(args[0])).path.rstrip('/')=='/api/kernels':
            if kernel_create['attempted']:
                raise RuntimeError('KERNEL_CREATE_OUTCOME_UNKNOWN_NO_AUTOMATIC_SECOND_POST')
            kernel_create['attempted']+=1
        return http.request(method,*args,**kwargs)
    class HTTP:
        def __getattr__(self,name):
            if name.lower() in ('get','post','put','delete','patch','head'):
                return lambda *args,**kwargs:routed_http(name.upper(),*args,**kwargs)
            return getattr(requests,name)
    manager.requests=HTTP()
    from sdk_websocket import load_websocket
    original=ws_module or load_websocket()
    class WebSocket:
        def __getattr__(self,name):
            if name!='WebSocketApp':return getattr(original,name)
            def create(*args,**kwargs):
                app=original.WebSocketApp(*args,**kwargs);run=app.run_forever
                def routed(*args,**kw):
                    kw.update(ws_options)
                    return run(*args,**kw)
                app.run_forever=routed;return app
            return create
    wsclient.websocket=WebSocket()
    result=(runtime_class or ColabRuntime)(session.url,session.token,**({'kernel_id':kernel_id} if kernel_id else {}))
    result.kernel_create_observation=kernel_create
    def execute(code,timeout=60,**kwargs):
        # Preserve an explicit technical timeout. None is forwarded, not omitted.
        reply=result.kernel_client.execute(code,timeout=timeout,allow_stdin=False)
        outputs=list(reply.get('outputs',[])) if reply else []
        if reply and reply.get('status')=='error' and not any(o.get('output_type')=='error' for o in outputs):
            outputs.append(dict(output_type='error',ename=reply.get('ename','RemoteError'),evalue='Remote operation failed; inspect private output'))
        return outputs
    result.execute_code=execute
    return result
