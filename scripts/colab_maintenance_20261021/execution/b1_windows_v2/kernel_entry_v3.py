"""Narrow new kernel entry: successful R6 protocol plus complete private evidence.

Original frozen v2 factories are not edited. No VM allocation or payload replay.
"""
from pathlib import Path
import time
from urllib.parse import urlsplit,urlunsplit,parse_qsl,urlencode
from binding import read,write
import transport
from sdk_websocket import load_websocket
from runtime_diagnostics import install
from error_evidence import record as private_error


def request(session,method,http,private,**kwargs):
    started=time.monotonic()
    response=None
    try:
        response=http.request(method,session.url.rstrip('/')+'/api/kernels',
            params={'authuser':'0','colab-runtime-proxy-token':session.token},
            headers={'X-Colab-Client-Agent':'colab-cli','X-Colab-Runtime-Proxy-Token':session.token},
            timeout=(5,60),**kwargs)
        response.raise_for_status();return response.json()
    except BaseException as exc:
        proof=private_error(private,'CONTROLLER_ERROR',exc)
        write(Path(private)/('KERNEL_HTTP_ERROR_'+str(time.time_ns())+'.json'),dict(method=method,
            error_type=type(exc).__name__,private_evidence=proof,elapsed_seconds=time.monotonic()-started))
        raise
    finally:
        if response is not None:response.close()


def select(session,private,http,sleep=time.sleep):
    private=Path(private);before=request(session,'GET',http,private)
    before_ids={v['id'] for v in before}
    write(private/'KERNEL_CREATE_INTENT.json',dict(before_ids=sorted(before_ids),maximum_POST_calls=1,epoch=time.time()))
    try:
        value=request(session,'POST',http,private,json={'name':'python3','path':None});kid=value['id']
        if kid in before_ids:raise ValueError('Kernel returned by POST existed before this one request')
        origin='EXACT_POST_RESPONSE'
    except Exception:
        kid=None
        for delay in (0,10,20):
            if delay:sleep(delay)
            try:after=request(session,'GET',http,private)
            except Exception:continue
            candidates={v['id'] for v in after}-before_ids
            if len(candidates)==1:kid=next(iter(candidates));break
            if len(candidates)>1:raise RuntimeError('Kernel outcome ambiguous, no second POST/exec') from None
        if kid is None:raise RuntimeError('Kernel outcome unconfirmed, no second POST/exec') from None
        origin='ONE_NEW_KERNEL_ID_ON_EXACT_OWNED_ENDPOINT_GET'
    write(private/'KERNEL_SELECTED.json',dict(kernel_id=kid,origin=origin,POST_attempts=1,epoch=time.time()))
    return kid


def open_runtime(session,private,http_session=None,sleep=time.sleep,ready_seconds=30,print_marker='E_WINDOWS_ENTRY_READY_V3'):
    """No numerical work. Only owned-kernel selection, readiness and one print."""
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    private=Path(private);private.mkdir(parents=True,exist_ok=True);protect(private)
    http=http_session or transport.plain_session();result=None
    try:
        kernel_id=select(session,private,http,sleep)
        selected=load_websocket()
        class QueryModule:
            def __getattr__(self,name):
                if name!='WebSocketApp':return getattr(selected,name)
                def create(url,*args,**kwargs):
                    parsed=urlsplit(url);query=dict(parse_qsl(parsed.query,keep_blank_values=True))
                    query.update(authuser='0',**{'colab-runtime-proxy-token':session.token})
                    url=urlunsplit(parsed._replace(query=urlencode(query)))
                    return selected.WebSocketApp(url,*args,**kwargs)
                return create
        result=transport.runtime(session,http_session=http,ws_module=QueryModule(),kernel_id=kernel_id)
        install(private/'wss')
        kernel=result.kernel_client;channel=kernel._manager.client
        if not channel.connection_ready.wait(ready_seconds):raise RuntimeError('WebSocket ready event unconfirmed; no payload')
        if not channel.kernel_socket or not channel.kernel_socket.sock or not channel.kernel_socket.sock.connected:
            raise RuntimeError('WebSocket socket is not connected; no payload')
        write(private/'WSS_READY.json',dict(kernel_id=kernel_id,connection_ready=True,socket_connected=True,
            websocket_version=selected.__version__,correct_runtime_query_bound=True,epoch=time.time()))
        outputs=result.execute_code('print('+repr(print_marker)+')',timeout=60)
        write(private/'INITIAL_PRINT_OUTPUTS.json',dict(outputs=outputs))
        if any(v.get('output_type')=='error' for v in outputs) or not any(print_marker in v.get('text','') for v in outputs):
            raise RuntimeError('Initial no-model print reply not confirmed; payload withheld')
        write(private/'ENTRY_GATE_PASS.json',dict(kernel_id=kernel_id,print_returned=True,model_calls=0,epoch=time.time()))
        return result
    except BaseException as exc:
        proof=private_error(private,'REMOTE_CREATE',exc)
        write(private/('ENTRY_GATE_ERROR_'+str(time.time_ns())+'.json'),dict(error_type=type(exc).__name__,
            evidence=proof,payload_sent=False,old_failure_cause_not_inferred=True))
        if result is not None:result.stop()
        raise
