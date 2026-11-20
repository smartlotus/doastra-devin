"""New task-process WSS observability decorator, leaving frozen transports untouched."""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
from consumer import Live
from error_evidence import record as private_exception


def append(private,event):
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    private=Path(private);private.mkdir(parents=True,exist_ok=True);protect(private)
    data=(json.dumps(dict(event,epoch=time.time()),ensure_ascii=False)+'\n').encode()
    with (private/'WSS_EVENTS_PRIVATE.jsonl').open('ab') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())


def install(private):
    """Call after the existing factory routes an SDK instance; no connection here."""
    import jupyter_kernel_client.wsclient as wsclient
    original=wsclient.websocket
    class Observed:
        def __getattr__(self,name):
            if name!='WebSocketApp':return getattr(original,name)
            def create(*args,**kwargs):
                old_error=kwargs.get('on_error');old_close=kwargs.get('on_close');old_open=kwargs.get('on_open')
                def error(app,value):
                    try:
                        exc=value if isinstance(value,BaseException) else RuntimeError(str(value))
                        proof=private_exception(private,'WSS_ON_ERROR',exc)
                        append(private,dict(event='WSS_ON_ERROR',error_type=type(exc).__name__,proof=proof))
                    except Exception:pass  # Never replace the original SDK callback with a logging failure.
                    finally:
                        if old_error:old_error(app,value)
                def close(app,code,message):
                    try:append(private,dict(event='WSS_ON_CLOSE',close_code=code,close_message_private=message))
                    except Exception:pass
                    finally:
                        if old_close:old_close(app,code,message)
                def opened(app):
                    try:append(private,dict(event='WSS_ON_OPEN'))
                    except Exception:pass
                    finally:
                        if old_open:old_open(app)
                kwargs.update(on_error=error,on_close=close,on_open=opened)
                append(private,dict(event='WSS_APP_CONSTRUCTED',URL_recorded=False))
                return original.WebSocketApp(*args,**kwargs)
            return create
    wsclient.websocket=Observed()


class DiagnosticLive(Live):
    def runtime(self,session):
        from kernel_entry_v3 import open_runtime
        return open_runtime(session,Path(self.binding['private_dir'])/'kernel_entry_v3')
