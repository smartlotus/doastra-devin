import json
from pathlib import Path
import unittest
import uuid
from unittest.mock import patch
from research.act_time_kaggle_20261026.revision006.session import Session
from research.act_time_kaggle_20261026.revision006 import prepare
from research.act_time_20261021.formal_contract import digest,read
from research.act_time_20261021.formal_ledger import Ledger


class Publisher:
    def __init__(self):self.calls=[]
    def boundary(self,unit):self.calls.append(unit)
    def publish_unit(self,*a):raise AssertionError('No fake science/persistence in session test')
    def publish_open(self,*a):raise AssertionError('No fake science/persistence in session test')


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.folder=prepare.ROOT/'reports/act_time_kaggle_20261026/revision006/tests'/uuid.uuid4().hex
        self.folder.mkdir(parents=True)
        self.contract=prepare.SEALED/'CONTRACT_METADATA_BOUND.json'
        self.plan=prepare.ROOT/'research/act_time_kaggle_20261026/PROSPECTIVE_QUALIFICATION_001.json'
        self.publisher=Publisher();self.boot='fixture-boot';self.model=object();self.load_count=0
    def session(self):return Session(prepare.SEALED,self.contract,self.folder,self.plan,self.boot,self.publisher,lambda:self.boot)
    def runner(self,*args):
        self.load_count+=1
        return self.model,{},'MODEL_ID',dict(status='PROSPECTIVE_QUALIFICATION_PASS',boot_id=self.boot,
            model_identity='MODEL_ID',contract_identity=digest(read(self.contract)))
    def test_same_object_reused_no_second_qualification(self):
        s=self.session();s.qualify(self.runner)
        def evaluate(contract,folder,model,stats,identity,native,unit,opened,**kwargs):
            self.assertIs(model,self.model)
            kwargs['before_unit'](contract['unit_order'][0]);return 'evaluated'
        self.assertEqual(s.evaluate(evaluate,lambda e:None),'evaluated')
        self.assertEqual(s.evaluate(evaluate,lambda e:None),'evaluated')
        self.assertEqual(self.load_count,1)
        with self.assertRaises(RuntimeError):s.qualify(self.runner)
    def test_failed_qualification_no_retry(self):
        s=self.session()
        def fail(*args):raise RuntimeError('Synthetic failure')
        with self.assertRaises(RuntimeError):s.qualify(fail)
        with self.assertRaises(RuntimeError):s.qualify(self.runner)
        with self.assertRaises(RuntimeError):s.evaluate()
        self.assertEqual(self.load_count,0)
    def test_unknown_open_blocks_before_load(self):
        ledger=Ledger(self.folder/'formal',read(self.contract));ledger.open(ledger.next_unit()['id'])
        with self.assertRaises(ValueError):self.session()
        self.assertEqual(self.load_count,0)
    def test_boot_change_blocks_formal(self):
        s=self.session();s.qualify(self.runner);self.boot='changed'
        with self.assertRaises(RuntimeError):s.evaluate()
    def test_overlay_preparation_original_contract_and_tighter_cap(self):
        settings=dict(package_root='/tmp/acttime006/package',private_root='/tmp/acttime006/private',
            output='/tmp/acttime006/science',access_input='/kaggle/input/private/access.json',
            bootstrap_sha256='1'*64,environment_admission='/tmp/acttime006/ACTUAL_ENVIRONMENT.json',
            plan_path='/tmp/acttime006/package/research/act_time_kaggle_20261026/PROSPECTIVE_QUALIFICATION_001.json',
            wall_seconds=43200,prior_outer_cap_seconds=3600,provider_cap_evidence=dict(path='/tmp/actual-provider-cap.json',sha256='2'*64))
        result=prepare.prepare(self.folder/'packet',settings)
        cfg=read(self.folder/'packet/CONFIG.json');self.assertEqual(cfg['wall_seconds'],3600)
        self.assertEqual(cfg['units'],read(self.contract)['unit_order'])
        self.assertEqual(result['science_calls'],0)
        overlay=read(self.folder/'packet/SOURCE_OVERLAY.json')
        import hashlib
        for name,body in overlay['files'].items():
            self.assertEqual(hashlib.sha256(body.encode()).hexdigest(),overlay['sha256'][name])
    def test_unit_timer_preserves_shorter_outer_alarm(self):
        from research.act_time_kaggle_20261026.revision006 import worker
        with patch.object(worker.signal,'ITIMER_REAL',0,create=True),patch.object(worker.signal,'getitimer',return_value=(30,0),create=True),patch.object(worker.signal,'setitimer',create=True) as timer,patch.object(worker.time,'monotonic',return_value=100):
            deadline=worker.Deadline(43200);deadline.arm(840)
            self.assertEqual(timer.call_args.args,(0,30))
        with patch.object(worker.time,'monotonic',return_value=131):
            with self.assertRaises(TimeoutError):deadline.arm(840)
    def test_fired_one_shot_unit_alarm_cannot_reopen_for_persistence(self):
        from research.act_time_kaggle_20261026.revision006 import worker
        with patch.object(worker.signal,'ITIMER_REAL',0,create=True),patch.object(worker.signal,'getitimer',return_value=(0,0),create=True),patch.object(worker.signal,'setitimer',create=True) as timer,patch.object(worker.time,'monotonic',return_value=100):
            deadline=worker.Deadline(43200);deadline.arm(840)
        # OS alarm has fired and reset to0, but the stored unit end remains940.
        with patch.object(worker.time,'monotonic',return_value=941):
            from unittest.mock import Mock
            provider=Mock()
            with self.assertRaises(TimeoutError):worker.remaining_persistence(deadline,provider)
            provider.assert_not_called()
    def test_persistence_rearms_only_remaining_current_deadline(self):
        from research.act_time_kaggle_20261026.revision006 import worker
        with patch.object(worker.signal,'ITIMER_REAL',0,create=True),patch.object(worker.signal,'getitimer',return_value=(0,0),create=True),patch.object(worker.signal,'setitimer',create=True) as timer,patch.object(worker.time,'monotonic',return_value=100):
            deadline=worker.Deadline(43200);deadline.arm(840)
            with patch.object(worker.time,'monotonic',return_value=900):
                self.assertEqual(worker.remaining_persistence(deadline,lambda:'done'),'done')
                self.assertEqual(timer.call_args.args,(0,40))


if __name__=='__main__':unittest.main()
