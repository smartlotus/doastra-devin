"""Real SDK/manager/factory with only external HTTP and WebSocket I/O substituted."""
from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
from urllib.parse import urlsplit, parse_qs


def run(output):
    from . import windows_route_r6 as route
    route.load_sdk()
    from . import host_transport_r6 as transport
    from scripts.colab_maintenance_20261021.execution.b1_windows_v1 import sdk_websocket
    import websocket as ambient
    ambient_version = ambient.__version__
    selected = sdk_websocket.load_websocket()
    if selected.__version__ != '1.9.2' or selected is ambient:
        raise ValueError('Exact private factory not selected')

    class Response:
        def __init__(self, value): self.value = value
        def raise_for_status(self): pass
        def json(self): return self.value
        def close(self): pass

    class HTTP:
        def __init__(self, mode='ok'): self.mode=mode; self.calls=[]; self.posted=False
        def request(self, method, url, **kwargs):
            self.calls.append((method, urlsplit(url).path))
            if method == 'POST':
                if self.posted: raise ValueError('Duplicate POST reached external boundary')
                self.posted=True
                if self.mode != 'ok': raise TimeoutError('Fixture: response lost')
                return Response(dict(id='kernel_fixture', execution_state='idle'))
            if urlsplit(url).path.endswith('/kernel_fixture'):
                return Response(dict(id='kernel_fixture', execution_state='idle'))
            values=[]
            if self.posted and self.mode != 'missing': values=[dict(id='kernel_fixture')]
            if self.posted and self.mode == 'ambiguous': values.append(dict(id='another_kernel'))
            return Response(values)

    session=SimpleNamespace(url='https://owned-fixture.invalid', token='OFFLINE_FIXTURE_NOT_A_CREDENTIAL')
    results=[]
    with tempfile.TemporaryDirectory(prefix='pusht_r6_') as temporary:
        root=Path(temporary)
        for mode, accepted in [('ok', True), ('lost', True), ('missing', False), ('ambiguous', False)]:
            http=HTTP(mode); directory=root/mode
            try:
                value=route.select_kernel(session, directory, http=http, sleep=lambda _: None)
                passed=value=='kernel_fixture'
            except RuntimeError:
                passed=False
            if passed != accepted or sum(m=='POST' for m,_ in http.calls)!=1:
                raise ValueError('Kernel outcome reconciliation failed: '+mode)
            # Same receipt cannot produce a second POST even after an attempted rerun.
            try: route.select_kernel(session, directory, http=http, sleep=lambda _: None)
            except FileExistsError: pass
            else: raise ValueError('Existing kernel intent permitted re-entry')
            if sum(m=='POST' for m,_ in http.calls)!=1: raise ValueError('Re-entry duplicated POST')
            results.append(mode)

        old_plain, old_transport_plain=route.plain_session, transport.plain_session
        old_run=selected.WebSocketApp.run_forever
        captured=[]; alive=True
        class Wire:
            def __init__(self): self.connected=alive; self.close_frame=None
            def close(self, **kwargs): self.connected=False
        def fake_network(app, *args, **kwargs):
            query=parse_qs(urlsplit(app.url).query)
            if query.get('colab-runtime-proxy-token') != [session.token] or query.get('authuser') != ['0']:
                raise ValueError('Actual factory lost Colab query parameters')
            if kwargs.get('http_proxy_host') not in ('127.0.0.1','localhost','::1'):
                raise ValueError('Existing object-level proxy not forwarded')
            captured.append(dict(host=urlsplit(app.url).hostname, scheme=urlsplit(app.url).scheme))
            app.sock=Wire(); app.on_open(app)
        try:
            selected.WebSocketApp.run_forever=fake_network
            for label, expected in [('ready',True),('closed',False)]:
                http=HTTP(); route.plain_session=lambda: http; transport.plain_session=lambda: http
                alive=expected; value=None
                try:
                    value=route.runtime(session,root/label)
                    passed=True
                except RuntimeError as exc:
                    if 'closed' not in str(exc): raise
                    passed=False
                finally:
                    if value: value.stop()
                if passed != expected: raise ValueError('Actual SDK readiness boundary failed')
                if sum(m=='POST' for m,_ in http.calls)!=1:
                    raise ValueError('Actual ColabRuntime created a second kernel')
                results.append(label)
        finally:
            route.plain_session,transport.plain_session=old_plain,old_transport_plain
            selected.WebSocketApp.run_forever=old_run
    if ambient.__version__ != ambient_version: raise ValueError('Ambient websocket was replaced')
    result=dict(status='PASS_LOCAL_REAL_SDK_WITH_EXTERNAL_IO_FIXTURES',cases=results,
                selected_websocket=selected.__version__,ambient_websocket=ambient_version,
                actual_factory_and_manager=True,one_POST_per_case=True,
                GET_only_after_unknown_POST=True,closed_socket_payload_refused=True,
                real_WSS_handshake='NOT_TESTED',real_VM_calls=0,model_calls=0)
    Path(output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result))


if __name__=='__main__':
    import sys
    run(sys.argv[1])
