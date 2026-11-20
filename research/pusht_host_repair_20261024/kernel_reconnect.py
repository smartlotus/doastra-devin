"""Reconnect a proved original kernel without creating a replacement or payload."""
from pathlib import Path
from research.act_time_20261021.formal_contract import read


def connect(binding,session,transport):
    from kernel_entry_v3 import request
    from sdk_websocket import load_websocket
    from urllib.parse import urlsplit,urlunsplit,parse_qsl,urlencode
    owned=read(Path(binding['run_dir'])/'BINDING.json')
    if session.endpoint!=owned['endpoint']:
        raise ValueError('Original closeout endpoint required')
    private=Path(binding['private_dir'])/'kernel_entry_v5'
    selected=read(private/'KERNEL_SELECTED.json')
    gate=read(private/'ENTRY_GATE_PASS.json')
    kid=selected['kernel_id']
    if not isinstance(kid,str) or not kid or gate.get('kernel_id')!=kid or gate.get('print_returned') is not True:
        raise ValueError('Original successful kernel entry required')
    api=transport.plain_session()
    class ReadOnlyHTTP:
        def request(self,method,*args,**kwargs):
            if method.upper()!='GET':raise ValueError('Closeout forbids kernel mutation')
            return api.request(method,*args,**kwargs)
    http=ReadOnlyHTTP()
    kernels=request(session,'GET',http,private)
    if sum(v.get('id')==kid for v in kernels)!=1:
        raise ValueError('Original kernel no longer present; no replacement')
    websocket=load_websocket()
    class QueryModule:
        def __getattr__(self,name):
            if name!='WebSocketApp':return getattr(websocket,name)
            def create(url,*args,**kwargs):
                parsed=urlsplit(url);query=dict(parse_qsl(parsed.query,keep_blank_values=True))
                query.update(authuser='0',**{'colab-runtime-proxy-token':session.token})
                return websocket.WebSocketApp(urlunsplit(parsed._replace(query=urlencode(query))),*args,**kwargs)
            return create
    runtime=transport.runtime(session,http_session=http,ws_module=QueryModule(),kernel_id=kid)
    try:
        channel=runtime.kernel_client._manager.client
        if (not channel.connection_ready.wait(30) or not channel.kernel_socket
                or not channel.kernel_socket.sock or not channel.kernel_socket.sock.connected):
            raise RuntimeError('Original kernel reconnect not confirmed')
        return runtime
    except BaseException:
        runtime.stop()
        raise
