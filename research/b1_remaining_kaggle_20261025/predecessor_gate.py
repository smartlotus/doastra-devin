"""Require retained, byte-verified immutable predecessor data before GPU dispatch."""
from pathlib import Path
import time
import json
from .dataset_transport import validate
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha


def verified(packet, operation):
    packet,operation=Path(packet),Path(operation)
    value=validate(packet)
    if value['role']!='ACCEPTED_B1_PREDECESSOR':raise ValueError('Formal predecessor required')
    expected=dict(value['files'],**{'PACKET.json':dict(bytes=(packet/'PACKET.json').stat().st_size,
                                                   sha256=sha(packet/'PACKET.json'))})
    intent=dict(packet_id=value['packet_id'],packet_sha256=sha(packet/'PACKET.json'),
                dataset_ref=value['dataset_ref'],private=True,version=1,automatic_replay=False)
    if read(operation/'INTENT.json')!=intent:raise ValueError('Predecessor upload intent differs')
    required=dict(status='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED',dataset_ref=value['dataset_ref']+'/1',
        packet_id=value['packet_id'],packet_sha256=sha(packet/'PACKET.json'),role=value['role'],files=expected,
        private=True,model_input_admitted=False,gpu_calls=0)
    if read(operation/'READBACK.json')!=required:raise ValueError('Actual complete readback receipt required')
    for name,item in expected.items():
        path=operation/'readback'/name
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('Retained provider readback bytes differ')
    return required


def transfer(packet, operation, bridge, stopping, *, clock=time.monotonic,sleep=time.sleep):
    """At most one create; only read reconciliation may repeat, for at most1800s."""
    packet,operation=Path(packet),Path(operation);deadline=clock()+1800
    if stopping():raise RuntimeError('STOP before predecessor transfer')
    if not operation.exists():
        # Any unknown create remains in its operation directory; never send again.
        bridge('create',packet,operation,timeout=1800)
    for attempt in range(8):
        if stopping():raise RuntimeError('STOP before predecessor readback')
        if clock()>=deadline:raise TimeoutError('Predecessor readback deadline; no GPU submission')
        if (operation/'READBACK.json').exists():return verified(packet,operation)
        result=json.loads(bridge('reconcile',packet,operation,timeout=min(300,deadline-clock())))
        if result.get('status')=='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED':
            return verified(packet,operation)
        if result.get('status')!='INDEX_PENDING_NO_GPU':
            raise ValueError('Predecessor readback unresolved; no GPU submission')
        if attempt<7:
            for _ in range(3):
                if stopping():raise RuntimeError('STOP during predecessor indexing wait')
                sleep(min(10,max(0,deadline-clock())))
    raise TimeoutError('Predecessor index remains pending; no GPU submission')
