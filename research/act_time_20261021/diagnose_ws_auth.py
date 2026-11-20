"""Real frozen SDK URL construction; only external HTTP/WSS I/O is substituted."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[2]


def run():
    here = ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'
    sys.path.insert(0, str(here))
    import transport
    from sdk_websocket import load_websocket
    from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk
    load_sdk()
    selected = load_websocket()
    assert hashlib.sha256((here/'transport.py').read_bytes()).hexdigest() == '4196fc1a566c355a54bc1efcb59f202ae118e049a5ec634fde54c62a6af1a632'
    session = SimpleNamespace(url='https://owned-fixture.invalid', token='OFFLINE_FIXTURE_NOT_A_CREDENTIAL')

    class Response:
        def raise_for_status(self): pass
        def json(self): return dict(id='kernel_fixture', execution_state='idle')
        def close(self): pass

    class HTTP:
        def __init__(self): self.calls = []
        def request(self, method, url, **kwargs):
            assert urlsplit(url).hostname == 'owned-fixture.invalid'
            self.calls.append(dict(method=method, path=urlsplit(url).path))
            return Response()

    class Wire:
        connected = True
        close_frame = None
        def close(self, **kwargs): self.connected = False

    captured = []
    def fake_network(app, *args, **kwargs):
        query = parse_qs(urlsplit(app.url).query)
        captured.append(dict(query_keys=sorted(query),
            colab_proxy_token_present=query.get('colab-runtime-proxy-token') == [session.token],
            authuser_present=query.get('authuser') == ['0'],
            generic_jupyter_token_present=query.get('token') == [session.token],
            header_keys=sorted(app.header) if isinstance(app.header, dict) else [],
            existing_proxy_forwarded=kwargs.get('http_proxy_host') in ('127.0.0.1', 'localhost', '::1')))
        app.sock = Wire()
        app.on_open(app)

    class QueryModule:
        """Same query injection used by the already executed mainline R6 path."""
        def __getattr__(self, name):
            if name != 'WebSocketApp': return getattr(selected, name)
            def create(url, *args, **kwargs):
                parsed = urlsplit(url)
                query = dict(parse_qsl(parsed.query))
                query.update(authuser='0', **{'colab-runtime-proxy-token': session.token})
                return selected.WebSocketApp(urlunsplit(parsed._replace(query=urlencode(query))), *args, **kwargs)
            return create

    original = selected.WebSocketApp.run_forever
    results = {}
    try:
        selected.WebSocketApp.run_forever = fake_network
        for name, factory in [('frozen_ACT002', selected), ('R6_query_adapter', QueryModule())]:
            http = HTTP()
            runtime = transport.runtime(session, http_session=http, ws_module=factory)
            try:
                client = runtime.kernel_client
                assert client._manager.client.connection_ready.is_set()
                row = dict(captured[-1], synthetic_HTTP_calls=http.calls,
                           real_sdk_and_jupyter_factory=True)
                results[name] = row
            finally:
                runtime.stop()
    finally:
        selected.WebSocketApp.run_forever = original
    assert not results['frozen_ACT002']['colab_proxy_token_present']
    assert not results['frozen_ACT002']['authuser_present']
    assert results['R6_query_adapter']['colab_proxy_token_present']
    assert results['R6_query_adapter']['authuser_present']
    return dict(status='REAL_FROZEN_FACTORY_COLAB_WSS_QUERY_LOSS_REPRODUCED', results=results,
        actual_network_calls=0, VM_calls=0, model_calls=0,
        scope='Demonstrates a compatibility defect and a locally effective repair; original paid failure root cause remains unproven without its discarded error details.',
        known_working_reference='research/pusht_min_train_20261021/windows_route_r6.py')


if __name__ == '__main__':
    result = run()
    path = ROOT/'reports/act_time_20261021/ACT002_WSS_AUTH_REPRO.json'
    with path.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps(result))
