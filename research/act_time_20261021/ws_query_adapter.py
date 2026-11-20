"""Colab query compatibility repair on the existing runtime and kernel lifecycle."""
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def runtime(session, evidence_dir, *, transport, websocket_module,
            http=None, sleep=None, install_observer=None):
    from research.pusht_min_train_20261021.windows_route_r6 import select_kernel
    from scripts.colab_cli_20261020.allocation_intent import record
    import time
    evidence_dir = Path(evidence_dir)
    api = http if http is not None else transport.plain_session()
    kernel_id = select_kernel(session, evidence_dir, http=api, sleep=sleep or time.sleep)

    class QueryModule:
        def __getattr__(self, name):
            if name != 'WebSocketApp':
                return getattr(websocket_module, name)
            def create(url, *args, **kwargs):
                parsed = urlsplit(url)
                query = dict(parse_qsl(parsed.query))
                query.update(authuser='0', **{'colab-runtime-proxy-token': session.token})
                return websocket_module.WebSocketApp(
                    urlunsplit(parsed._replace(query=urlencode(query))), *args, **kwargs)
            return create

    result = transport.runtime(session, http_session=api, ws_module=QueryModule(), kernel_id=kernel_id)
    try:
        # The SDK starts WSS lazily. Install diagnostics before touching kernel_client.
        if install_observer is not None:
            install_observer()
        kernel = result.kernel_client
        channel = kernel._manager.client
        def ready():
            socket = channel.kernel_socket
            return (channel.connection_ready.is_set() and socket is not None
                    and socket.sock is not None and socket.sock.connected)
        if not channel.connection_ready.wait(30) or not ready():
            raise RuntimeError('Colab WSS not ready/connected; no payload sent')
        original_execute = result.execute_code
        def execute(code, **kwargs):
            if not ready():
                raise RuntimeError('Colab WSS closed before payload; no re-execution')
            return original_execute(code, **kwargs)
        result.execute_code = execute
        record(evidence_dir/'WSS_READY.json', dict(kernel_id=kernel_id,
            connection_ready=True, socket_connected=True,
            websocket_version=websocket_module.__version__, observed_epoch=time.time()))
        return result
    except BaseException:
        result.stop()
        raise
