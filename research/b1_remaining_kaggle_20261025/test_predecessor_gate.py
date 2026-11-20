import json
from pathlib import Path
import tempfile
import unittest
from .test_dataset_transport import fixture_packet,API
from .dataset_transport import create_once,reconcile
from .predecessor_gate import transfer,verified
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,digest


class GateTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime')
        self.addCleanup(tmp.cleanup);self.root=Path(tmp.name);self.packet=self.root/'packet'
        value=fixture_packet(self.packet);value['role']='ACCEPTED_B1_PREDECESSOR'
        value['packet_id']=digest({k:v for k,v in value.items() if k not in ('packet_id','dataset_ref')})
        atomic(self.packet/'PACKET.json',value,replace=True)
        self.operation=self.root/'operation';self.api=API();self.actions=[];self.pending=0
    def bridge(self,action,packet,operation,**kw):
        self.actions.append(action)
        if action=='create':value=create_once(packet,operation,self.api)
        elif self.pending:self.pending-=1;value={'status':'INDEX_PENDING_NO_GPU'}
        else:value=reconcile(packet,operation,self.api,describe=lambda *a:dict(private=True,version=1))
        return json.dumps(value)
    def test_create_is_followed_by_actual_readback_before_return(self):
        self.pending=1
        value=transfer(self.packet,self.operation,self.bridge,lambda:False,sleep=lambda _:None)
        self.assertEqual(self.actions,['create','reconcile','reconcile'])
        self.assertEqual(value,verified(self.packet,self.operation));self.assertEqual(self.api.calls,1)
    def test_pending_index_never_passes_and_create_is_not_repeated(self):
        self.pending=100
        with self.assertRaises(TimeoutError):transfer(self.packet,self.operation,self.bridge,lambda:False,sleep=lambda _:None)
        self.assertEqual(self.actions.count('create'),1);self.assertFalse((self.operation/'READBACK.json').exists())
        self.pending=0;transfer(self.packet,self.operation,self.bridge,lambda:False,sleep=lambda _:None)
        self.assertEqual(self.actions.count('create'),1)
    def test_forged_success_without_receipt_or_changed_retained_bytes_reject(self):
        self.bridge('create',self.packet,self.operation)
        with self.assertRaises(FileNotFoundError):
            transfer(self.packet,self.operation,lambda *a,**k:json.dumps({'status':'PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED'}),lambda:False)
        self.bridge('reconcile',self.packet,self.operation)
        (self.operation/'readback/state.pt').write_bytes(b'corrupted')
        with self.assertRaises(ValueError):verified(self.packet,self.operation)
    def test_stop_never_creates_dataset(self):
        with self.assertRaisesRegex(RuntimeError,'STOP'):transfer(self.packet,self.operation,self.bridge,lambda:True)
        self.assertEqual(self.actions,[])

if __name__=='__main__':unittest.main()
