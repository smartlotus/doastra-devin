"""Exercise the repaired factory through the real SDK with external I/O fixtures."""
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
import hashlib
import json
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]


def run():
    sys.path.insert(0, str(ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'))
    import transport
    from sdk_websocket import load_websocket
    from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk
    from .ws_query_adapter import runtime
    load_sdk(); selected = load_websocket()
    class Response:
        def __init__(self, value): self.value = value
        def raise_for_status(self): pass
        def json(self): return self.value
        def close(self): pass
    class HTTP:
        def __init__(self, mode): self.mode=mode; self.calls=[]; self.posted=False
        def request(self, method, url, **kwargs):
            assert urlsplit(url).hostname == 'owned-fixture.invalid'
            self.calls.append((method,urlsplit(url).path))
            if method == 'POST':
                assert not self.posted; self.posted=True
                if self.mode != 'ok': raise TimeoutError('OFFLINE_LOST_POST_RESPONSE')
                return Response(dict(id='kernel_fixture',execution_state='idle'))
            if urlsplit(url).path.endswith('/kernel_fixture'):
                return Response(dict(id='kernel_fixture',execution_state='idle'))
            values=[dict(id='kernel_fixture')] if self.posted and self.mode != 'missing' else []
            if self.posted and self.mode == 'ambiguous': values.append(dict(id='another_kernel'))
            return Response(values)
    class Wire:
        connected=True
        close_frame=None
        def close(self, **kw): self.connected=False
    session=SimpleNamespace(url='https://owned-fixture.invalid',token='OFFLINE_FIXTURE_NOT_A_CREDENTIAL')
    folder=ROOT/'reports/act_time_20261021'/('local_ws_fix_'+uuid.uuid4().hex); folder.mkdir()
    original=selected.WebSocketApp.run_forever; captured=[]; observer=[False]
    def fake_network(app,*args,**kwargs):
        assert observer[0], 'Diagnostics must be installed before the actual WSS factory runs'
        query=parse_qs(urlsplit(app.url).query)
        assert query['authuser']==['0'] and query['colab-runtime-proxy-token']==[session.token]
        assert query['token']==[session.token] and query.get('session_id')
        assert kwargs['http_proxy_host'] in ('127.0.0.1','localhost','::1')
        captured.append(dict(query_keys=sorted(query),proxy_forwarded=True))
        app.sock=Wire();app.on_open(app)
    results=[]
    try:
        selected.WebSocketApp.run_forever=fake_network
        for mode,accepted in [('ok',True),('lost',True),('missing',False),('ambiguous',False)]:
            http=HTTP(mode);rt=None;observer[0]=False
            try:
                rt=runtime(session,folder/mode,transport=transport,websocket_module=selected,
                    http=http,sleep=lambda _:None,install_observer=lambda:observer.__setitem__(0,True))
                assert accepted
                rt.kernel_client._manager.client.kernel_socket.sock.connected=False
                try:rt.execute_code('THIS_PAYLOAD_MUST_NOT_BE_SENT')
                except RuntimeError as exc:assert 'closed before payload' in str(exc)
                else:raise AssertionError('Closed WSS accepted a payload')
            except RuntimeError:
                if accepted:raise
            finally:
                if rt:rt.stop()
            assert sum(method=='POST' for method,_ in http.calls)==1
            try:runtime(session,folder/mode,transport=transport,websocket_module=selected,http=http,sleep=lambda _:None)
            except FileExistsError:pass
            else:raise AssertionError('Same kernel intent was replayed')
            assert sum(method=='POST' for method,_ in http.calls)==1
            results.append(dict(case=mode,accepted=accepted,kernel_POST=1,replay_POST=0))
    finally:selected.WebSocketApp.run_forever=original
    return dict(status='ACT_WSS_QUERY_REPAIR_REAL_SDK_LOCAL_PASS',cases=results,
        actual_factory_parameters=captured,diagnostics_installed_before_WSS=True,
        closed_socket_payload_refused=True,real_network_calls=0,VM_calls=0,model_calls=0,
        adapter_sha256=hashlib.sha256((ROOT/'research/act_time_20261021/ws_query_adapter.py').read_bytes()).hexdigest(),
        integration='Drop-in runtime factory for E shared entry; no controller or global setting changes',
        real_WSS_handshake='PENDING_CENTRAL_CPU_ACCEPTANCE')


if __name__=='__main__':
    result=run();output=ROOT/'reports/act_time_20261021/WS_QUERY_REPAIR_VERIFICATION.json'
    with output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))
