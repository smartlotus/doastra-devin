"""Fake access files and probe callbacks only; zero real credential/network use."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from .access_exchange import worker_offer, worker_confirm, host_promote
from .verify import reject


def main():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);old=json.dumps(dict(access_token='fake-old',expires_at_epoch=1000,scopes=['fixture'])).encode()
        new=json.dumps(dict(access_token='fake-new',expires_at_epoch=2000,scopes=['fixture'])).encode()
        checksum=lambda x:hashlib.sha256(x).hexdigest()
        worker=root/'worker';worker.mkdir();slot=worker/'active.json';slot.write_bytes(old)
        guard=root/'guard.json';guard.write_bytes(old);candidate=worker/'candidate.json';candidate.write_bytes(new)
        request=dict(request_id='fixture01',endpoint='fixture-exact-endpoint',contract_sha256='a'*64,
                     namespace_parent_id='1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI',previous_slot_sha256=checksum(old),minimum=120,
                     boundary=dict(unit_id='C0-step25',unit_open=False,pending_objects=0,scientific_write_inflight=False))
        offer=dict(request,candidate_sha256=checksum(new),candidate_bytes=len(new),expires_at_epoch=2000)
        probe=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',parent_id=request['namespace_parent_id'],line='mx01',bytes=7,sha256='b'*64)
        seen=[]
        def original_probe(_):
            seen.append(json.loads(slot.read_bytes())['access_token']);return probe
        evidence=worker/'exchange01'
        active=worker_offer(request,offer,request,slot,candidate,evidence,original_probe,now=500)
        assert seen==['fake-new'] and guard.read_bytes()==old
        assert (evidence/'previous_access.json').read_bytes()==old
        bad=dict(active,status='CONTROLLER_CONFIRM',active_sha256='c'*64)
        reject(lambda:worker_confirm(bad,request,evidence))
        confirm=dict(active,status='CONTROLLER_CONFIRM')
        terminal=worker_confirm(confirm,request,evidence)
        reject(lambda:worker_confirm(confirm,request,evidence))
        reject(lambda:host_promote(request,active,dict(terminal,status='NOT_TERMINAL'),slot,guard,lambda p:7,lambda p:None,now=500))
        reject(lambda:host_promote(request,active,terminal,slot,guard,lambda p:6,lambda p:None,now=500))
        assert guard.read_bytes()==old
        result=host_promote(request,active,terminal,slot,guard,lambda p:7,lambda p:None,now=500)
        assert result['status']=='NEXT_UNIT_ACCESS_READY' and guard.read_bytes()==new
        reject(lambda:host_promote(request,active,terminal,slot,guard,lambda p:7,lambda p:None,now=500))
        expired=dict(offer,expires_at_epoch=2000)
        slot.write_bytes(old)
        reject(lambda:worker_offer(request,expired,request,slot,candidate,worker/'late',original_probe,now=1950))
        assert slot.read_bytes()==old and len(seen)==1
    print(json.dumps(dict(status='LOCAL_ACCESS_EXCHANGE_PRIMITIVES_PASS',real_credentials=0,OAuth_POSTs=0,
                         VM_calls=0,Contents_integration='NOT_TESTED',Windows_ACL='CALLBACK_NOT_QUALIFIED')))


if __name__=='__main__':main()
