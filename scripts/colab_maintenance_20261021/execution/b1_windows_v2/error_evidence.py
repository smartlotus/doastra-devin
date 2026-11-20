"""Complete private exception evidence; public output contains enums/hashes only."""
import hashlib
import json
from pathlib import Path
import traceback
import uuid

STAGES={'REMOTE_CREATE','REMOTE_CREATE_RESULT','PRIVATE_DIRECTORY','CAN_SUPERVISOR_DISPATCH',
        'COMPUTE_DISPATCH','PRIVATE_PROMOTION','CPU_PROBE_DISPATCH','CONTROLLER_ERROR'}


def record(private,label,error):
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    from binding import write
    private=Path(private);folder=private/('exception_'+uuid.uuid4().hex);folder.mkdir()
    protect(folder)
    seen=set();chain=[];pending=[error];stage=label if label in STAGES else 'UNKNOWN_STAGE';frames=[];traces=[]
    while pending:
        current=pending.pop(0)
        if current is None or id(current) in seen:continue
        seen.add(id(current));chain.append(dict(type=type(current).__name__,message=str(current),suppress_context=current.__suppress_context__))
        traces.append(''.join(traceback.format_exception(type(current),current,current.__traceback__,chain=False)))
        tb=current.__traceback__
        while tb:
            frame=tb.tb_frame;frames.append(frame.f_code.co_name)
            value=frame.f_locals.get('label')
            if isinstance(value,str) and value in STAGES:stage=value
            tb=tb.tb_next
        pending += [current.__cause__,current.__context__]
    data=(''.join(traceback.format_exception(type(error),error,error.__traceback__))+'\nALL_PRIVATE_CHAIN_NODES\n'+''.join(traces)).encode('utf8',errors='replace')
    # Even suppressed exception contexts are retained in the separate private chain.
    from binding import write as write_json
    write_json(folder/'CHAIN_PRIVATE.json',dict(chain=chain,traceback_frames=frames,stage=stage))
    path=folder/'TRACEBACK_PRIVATE.txt'
    with path.open('xb') as stream:
        import os
        stream.write(data);stream.flush();os.fsync(stream.fileno())
    protect(folder,verify=True)
    return dict(error_type=type(error).__name__,error_chain_types=[c['type'] for c in chain],stage=stage,
        private_exception=dict(directory=str(folder),traceback_bytes=len(data),traceback_sha256=hashlib.sha256(data).hexdigest(),
            chain_sha256=hashlib.sha256((folder/'CHAIN_PRIVATE.json').read_bytes()).hexdigest()),
        raw_message_in_public_record=False,private_ACL_verified=True)
