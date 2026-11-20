"""Own one kernel; use the already verified SDK WebSocket factory, never global installs."""
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

from .windows_route import load_sdk, proxy, plain_session, client
from scripts.colab_cli_20261020.allocation_intent import record, read
from scripts.colab_maintenance_20261021.execution.b1_windows_v1 import sdk_websocket


def kernel_request(session, method, http=None, **kwargs):
    api = http or plain_session()
    query = {'authuser': '0', 'colab-runtime-proxy-token': session.token}
    headers = {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': session.token}
    response = api.request(method, session.url.rstrip('/') + '/api/kernels',
                           params=query, headers=headers, timeout=(10, 60), **kwargs)
    try:
        response.raise_for_status()
        return response.json()
    finally:
        response.close()


def select_kernel(session, directory, http=None, sleep=time.sleep):
    """Persist intent before one POST. A timeout allows GET reconciliation only."""
    directory = Path(directory)
    before = kernel_request(session, 'GET', http)
    before_ids = {x['id'] for x in before}
    record(directory / 'KERNEL_CREATE_INTENT.json', dict(before_ids=sorted(before_ids),
           wall=time.time(), maximum_POST_calls=1, duplicate_POST_allowed=False))
    try:
        value = kernel_request(session, 'POST', http, json={'name': 'python3', 'path': None})
        kernel_id = value['id']
        if kernel_id in before_ids:
            raise ValueError('Kernel POST returned an already existing kernel')
        origin = 'EXACT_POST_RESPONSE'
    except Exception as exc:
        record(directory / 'KERNEL_POST_ERROR.json', dict(error_type=type(exc).__name__, wall=time.time()))
        kernel_id = None
        for delay in (0, 10, 20):
            if delay:
                sleep(delay)
            try:
                after = kernel_request(session, 'GET', http)
            except Exception:
                continue
            new_ids = {x['id'] for x in after} - before_ids
            if len(new_ids) == 1:
                kernel_id = next(iter(new_ids))
                break
            if len(new_ids) > 1:
                raise RuntimeError('Multiple new kernels; do not guess or create another') from None
        if kernel_id is None:
            raise RuntimeError('Kernel creation outcome unconfirmed; no second POST') from None
        origin = 'SINGLE_NEW_ID_ON_EXACT_OWNED_VM_GET'
    record(directory / 'KERNEL_SELECTED.json', dict(kernel_id=kernel_id, origin=origin,
           POST_attempts=1, wall=time.time()))
    return kernel_id


def runtime(session, directory):
    """Attach by exact ID; upstream's three startup retries cannot create kernels."""
    load_sdk()
    from . import host_transport_r6 as transport
    selected = sdk_websocket.load_websocket()
    # The delivered E helper imports its sibling by this name. Resolve the same
    # pinned object without replacing ambient websocket or another process.
    sibling = sys.modules.get('sdk_websocket')
    if sibling is not None and Path(sibling.__file__).resolve() != Path(sdk_websocket.__file__).resolve():
        raise RuntimeError('Different sdk_websocket sibling is already loaded')
    sys.modules['sdk_websocket'] = sdk_websocket
    kernel_id = select_kernel(session, directory)
    class QueryModule:
        def __getattr__(self, name):
            if name != 'WebSocketApp':
                return getattr(selected, name)
            def create(url, *args, **kwargs):
                parsed = urlsplit(url)
                query = dict(parse_qsl(parsed.query))
                query.update(authuser='0', **{'colab-runtime-proxy-token': session.token})
                url = urlunsplit(parsed._replace(query=urlencode(query)))
                return selected.WebSocketApp(url, *args, **kwargs)
            return create
    result = transport.runtime(session, ws_module=QueryModule(), kernel_id=kernel_id)
    try:
        kernel = result.kernel_client
        channel = kernel._manager.client
        if not channel.connection_ready.wait(30):
            raise RuntimeError('Actual WebSocket did not become ready; no payload sent')
        if not channel.kernel_socket or not channel.kernel_socket.sock or not channel.kernel_socket.sock.connected:
            raise RuntimeError('Actual WebSocket is closed; no payload sent')
    except BaseException:
        result.stop()
        raise
    record(Path(directory) / 'WSS_READY.json', dict(kernel_id=kernel_id,
           connection_ready=True, socket_connected=True, websocket_version=selected.__version__, wall=time.time()))
    return result
