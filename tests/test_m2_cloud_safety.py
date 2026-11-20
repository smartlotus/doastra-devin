"""Cloud control/evidence tests use no model, native environment, network or VM."""
from pathlib import Path
from contextlib import nullcontext
import importlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

BASE=Path(__file__).resolve().parents[1]/'scripts/colab_cli_20261020'
sys.path.insert(0,str(BASE))
cloud=importlib.import_module('m2_collect_cloud')
from m2_common import message,write,read


class Tests(unittest.TestCase):
    def test_partial_heartbeat_retains_prior_valid_slot_new_stop_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a,b=root/'A',root/'B'
            value=message(dict(contract_id='c',endpoint='owned',sequence=1,valid_until=2000,
                               cost=dict(continue_work=True,allow_root=True,sample_epoch=1000)))
            write(a,value);b.write_text('{"partial":')
            owner=cloud.Collector.__new__(cloud.Collector)
            owner.deadline=20000;owner.preparation_deadline=3000;owner.collection_started=None
            owner.cid='c';owner.auth={'endpoint':'owned'};owner.config={'heartbeat_paths':[str(a),str(b)],'stop_path':str(root/'STOP')}
            owner.cost={};owner.stop_new_work=False
            with patch.object(cloud.time,'time',return_value=1000):owner.guard()
            stop=message(dict(contract_id='c',endpoint='owned',sequence=2,valid_until=2000,
                              cost=dict(continue_work=False,sample_epoch=1001)))
            b.write_text(json.dumps(stop))
            with patch.object(cloud.time,'time',return_value=1001),self.assertRaises(ValueError):owner.guard()

    def test_provider_time_is_cumulative_per_root_not_reset_per_object(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'raw';source.write_bytes(b'fixed')
            owner=cloud.Collector.__new__(cloud.Collector);owner.cid='c';owner.deadline=99999;owner.root_sync_remaining=180
            clock=[1000]
            class Store:
                count=0
                def put(self,*args):
                    self.count+=1
                    if self.count==1:
                        clock[0]+=100
                        return {'tier':'PROVIDER_API_FULL_BYTE_SHA256_READBACK'}
                    clock[0]+=80;raise TimeoutError('Remaining80s exhausted')
            owner.store=Store()
            with patch.object(cloud,'ROOT',root),patch.object(owner,'guard'),patch.object(cloud,'until',return_value=nullcontext()), \
                    patch.object(cloud.time,'time',side_effect=lambda:clock[0]):
                owner.put(source,'opened',100)
                self.assertEqual(owner.root_sync_remaining,80)
                with self.assertRaises(TimeoutError):owner.put(source,'raw',100)
                self.assertEqual(owner.root_sync_remaining,0)
                with self.assertRaises(ValueError):owner.put(source,'commit',100)

    def test_unknown_prefix_keeps_native_pending_and_full160_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'raw_work/root_2036104000';folder.mkdir(parents=True)
            write(folder/'NATIVE_BUDGET.json',dict(charged={'live_controls':17},pending={'reserved':{'live_controls':1}}))
            owner=cloud.Collector.__new__(cloud.Collector);owner.active_child=None;owner.cid='synthetic'
            owner.opened={2036104000};owner.committed={};owner.pending=[];owner.root_sync_remaining=170
            owner.deadline=9999999999;owner.boot_id='fixture';owner.auth={'endpoint':'owned'}
            owner.history={'rows':[{'root':i,'status':'NOT_RUN'} for i in range(128)]}
            owner.contract={'collection_units':[{'root':2036104000+i,'ordinal':128+i} for i in range(32)]}
            with patch.object(cloud,'ROOT',root),patch.object(owner,'put',return_value={'tier':'FIXTURE_ONLY_NO_PROVIDER_CALL'}):
                owner.close('SyntheticNativeFailure')
            result=read(root/'RESULT.json')
            self.assertEqual(len(result['units']),160)
            self.assertEqual(result['outcomes']['UNKNOWN'],1)
            snapshot=result['unknown_native_costs_and_salvage']['2036104000']['native_snapshots']['NATIVE_BUDGET.json']
            self.assertEqual(snapshot['charged']['live_controls'],17)
            self.assertIsNotNone(snapshot['pending'])


if __name__=='__main__':unittest.main()
