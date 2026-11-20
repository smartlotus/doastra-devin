"""Per-process use of the user's existing proxy; no environment/system edits."""
from pathlib import Path
import json
import sys
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import getproxies

ROOT=Path(__file__).resolve().parents[2]


def load_sdk():
    # SDK/HTML helpers are pure Python; already-installed Windows dependencies
    # take precedence. No binary Linux module or package installation is used.
    import requests,pydantic,google.auth
    location=ROOT/'.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages'
    if str(location) not in sys.path:sys.path.append(str(location))
    from colab_cli.client import Client,Prod
    from colab_cli.runtime import ColabRuntime
    return Client,Prod,ColabRuntime


def proxy():
    values=getproxies();value=values.get('https') or values.get('http')
    if not value:raise RuntimeError('No existing user proxy; do not invent a route')
    if '://' not in value:value='http://'+value
    p=urlsplit(value)
    if p.scheme!='http' or p.hostname not in {'127.0.0.1','localhost','::1'}:
        raise RuntimeError('This consumer only reuses the observed existing loopback HTTP proxy')
    return value


def plain_session():
    import requests
    s=requests.Session();s.proxies.update({'https':proxy(),'http':proxy()})
    original=s.request
    def request(*args,**kwargs):
        kwargs.setdefault('timeout',(5,30));kwargs.setdefault('proxies',dict(s.proxies))
        return original(*args,**kwargs)
    s.request=request;return s


def client(token_path):
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import AuthorizedSession,Request
    Client,Prod,_=load_sdk();refresh_session=plain_session()
    credentials=Credentials.from_authorized_user_info(json.loads(Path(token_path).read_text(encoding='utf8')))
    refresh=Request(session=refresh_session)
    if not credentials.valid:
        credentials.refresh(refresh)
        # This is the task's local Colab credential copy, not the shared Drive master.
        Path(token_path).write_text(credentials.to_json(),encoding='utf8')
    session=AuthorizedSession(credentials,auth_request=refresh);original=session.request;route=proxy()
    def request(*args,**kwargs):
        kwargs.setdefault('timeout',(5,30));kwargs.setdefault('proxies',{'https':route,'http':route})
        return original(*args,**kwargs)
    session.request=request;return Client(Prod(),session)


def runtime(session):
    _,_,Runtime=load_sdk()
    import requests
    import jupyter_kernel_client.manager as manager
    import jupyter_kernel_client.wsclient as wsclient
    route_session=plain_session();route=urlsplit(proxy())
    # Only these imported modules in this one job process are routed. Other
    # processes, global requests, os.environ, registry and WSL remain unchanged.
    class HTTP:
        def __getattr__(self,name):
            if name.lower() in {'get','post','put','delete','patch','head'}:
                return lambda *a,**kw:route_session.request(name.upper(),*a,**kw)
            return getattr(requests,name)
    manager.requests=HTTP()
    original_ws=wsclient.websocket
    class WS:
        def __getattr__(self,name):
            if name!='WebSocketApp':return getattr(original_ws,name)
            def create(*args,**kwargs):
                app=original_ws.WebSocketApp(*args,**kwargs);run=app.run_forever
                def routed(**kw):
                    kw.update(http_proxy_host=route.hostname,http_proxy_port=route.port,proxy_type='http')
                    return run(**kw)
                app.run_forever=routed;return app
            return create
    wsclient.websocket=WS()
    result=Runtime(session.url,session.token)
    # Forward None explicitly to the underlying client. ColabRuntime's wrapper
    # omits None and thereby inherits the upstream10second execution default.
    def execute(code,**kwargs):
        reply=result.kernel_client.execute(code,timeout=None)
        return reply.get('outputs',[]) if reply else []
    result.execute_code=execute;return result
