"""Drain the prior formal exchange before serving the newest worker request."""
from pathlib import Path
from research.act_time_20261021.formal_contract import read
from research.act_time_20261021.formal_access import service


def advance(latest,*,private,service_fn=service,drive_factory=None,**arguments):
    private=Path(private)
    pending=[p for p in (private/'access_exchange').glob('*/REQUEST.json')
             if not (p.parent/'COMPLETE.json').exists()]
    if len(pending)>1:raise ValueError('Multiple unresolved access exchanges')
    request=read(pending[0]) if pending else latest
    if request is None:return dict(status='IDLE',request_id=None)
    if drive_factory is not None:arguments['drive']=drive_factory(request)
    done=service_fn(request,private=private,**arguments)
    return dict(status='COMPLETE' if done else 'PENDING',request_id=request['request_id'],
                drained_previous=bool(pending and latest and latest['request_id']!=request['request_id']))
