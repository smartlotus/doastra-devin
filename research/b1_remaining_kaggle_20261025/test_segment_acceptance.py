"""Small CPU artifact fixtures and adversarial semantic corruption checks."""
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
import torch
from research.pusht_formal_act_20261024.portable_unit.manifest import read,atomic,digest
from research.pusht_formal_act_20261024.portable_unit.state import save
from research.b1_exposure_screen_20261025.supervisor import archive_closed
from .segment_acceptance import audit,validate_capsule
from .segment_schedule import build
from .segment_worker import execute


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]
        self.dataset=root/'.runtime/b1_remaining_kaggle_20261025/original_inputs001'
        self.contract=read(self.dataset/'cubeplace_contract.json')
        self.prefix=read(root/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
        self.unit=build(self.contract,self.prefix)['units'][0];self.revision=getattr(self,'revision','a'*64)
        self.identity=digest(dict(contract_id=self.contract['contract_id'],model=self.unit['model'],runtime_revision_sha256=self.revision))
        self.tmp=tempfile.TemporaryDirectory(dir=root/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.child=self.root/'child';self.child.mkdir()
        ids=self.contract['data']['base30_ids']
        self.value=dict(identity=self.identity,step=0,sampled_windows=0,precision='fp32',scheduler=None,scaler=None,
            stats=self.contract['stats'],recipe={'fixture':'not-ACT'},platform={'fixture':'CPU'},elapsed=1.,
            model={'fixture.weight':torch.ones(2)},optimizer={'param_groups':[{'lr':1e-4,'params':[0]}],'state':{}},
            sampler=dict(rng=np.random.default_rng(886103).bit_generator.state,sample_trace=[],exposure=dict.fromkeys(ids,0)),
            rng=dict(python=random.Random(3).getstate(),numpy=np.random.RandomState(3).get_state(),
                     torch=torch.Generator().manual_seed(3).get_state(),cuda=[torch.zeros(16,dtype=torch.uint8)]),
            validation_history=[dict(step=0,l1=.5)])
        self.reference=copy.deepcopy(self.value)
        self.reference['optimizer']['state']={0:dict(step=torch.tensor(1.),exp_avg=torch.zeros(2),exp_avg_sq=torch.zeros(2))}
        value=self.value
        class Backend:
            def __init__(self,*unused):self.step=0;self.history=[];self.prior_elapsed=0.;self.platform=value['platform']
            def validate(self):self.history.append(dict(step=0,l1=.5));return .5
            def save(self,path,elapsed):
                save(path,value)
                from research.pusht_formal_act_20261024.portable_unit.manifest import sha
                return dict(step=0,sha256=sha(path),bytes=path.stat().st_size)
        execute(self.dataset,self.child/'result',self.unit,runtime_revision_sha256=self.revision,
                seconds=240,save_reserve_seconds=30,factory=Backend)
        atomic(self.child/'SUPERVISOR_INTENT.json',dict(seconds=240,shutdown_grace=30,automatic_replay=False))
        atomic(self.child/'CHILD_EXIT.json',dict(returncode=0,timed_out=False,forced_kill=False))
        self.provider=dict(kernel_id=123,version=1,ref='fixture/not-real',notebook_sha256='c'*64)

    def accept(self):
        path=self.root/'output.tar';receipt=archive_closed(self.child,path)
        return audit(path,receipt,contract=self.contract,prefix=self.prefix,unit=self.unit,
            revision=self.revision,source=dict(self.provider,source_verified=True),expected_provider=self.provider,
            terminal=dict(kernel_id=123,version=1,provider=dict(status='COMPLETE')),
            seconds=240,grace=30,reserve=30,reference=self.reference)

    def test_complete_fixture_archive_has_distinct_persistence_tier(self):
        result=self.accept()
        self.assertEqual(result['tier'],'KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK')
        self.assertEqual(result['optimizer_updates'],0)
        self.assertFalse(result['successor_admitted']);self.assertFalse(result['drive_persistence_verified'])

    def test_paused_complete_capsule_never_advances(self):
        p=self.child/'result/TERMINAL.json';v=read(p);v.update(stop_requested=True,pause_reason='SIGINT',status='PAUSED_COMPLETE_LOCAL_ONLY')
        p.write_text(json.dumps(v))
        with self.assertRaisesRegex(ValueError,'Paused/partial'):self.accept()

    def test_duplicate_operation_rejected_even_with_rehashed_archive(self):
        p=self.child/'result/EVENTS.jsonl';rows=p.read_text().splitlines();rows.insert(1,rows[1])
        p.write_text('\n'.join(rows)+'\n')
        with self.assertRaisesRegex(ValueError,'Missing/repeated'):self.accept()

    def test_terminal_elapsed_must_remain_within_unit_budget(self):
        p=self.child/'result/TERMINAL.json';v=read(p);v['elapsed_s']=241.
        p.write_text(json.dumps(v))
        with self.assertRaisesRegex(ValueError,'Terminal elapsed time'):
            self.accept()

    def test_seed_rng_history_and_optimizer_corruption_rejected(self):
        for field,change in [
            ('sampler',dict(self.value['sampler'],rng=np.random.default_rng(9).bit_generator.state)),
            ('validation_history',[dict(step=1000,l1=.5)]),
            ('optimizer',self.reference['optimizer']),
            ('rng',dict(self.value['rng'],cuda=[])),
        ]:
            value=dict(self.value);value[field]=change
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_capsule(value,self.unit,self.identity,self.contract,self.reference)

    def test_training_trace_and_inherited_history_checked(self):
        unit=build(self.contract,self.prefix)['units'][1]
        value=copy.deepcopy(self.value);value.update(step=1000,sampled_windows=4000,elapsed=2.)
        value['validation_history'].append(dict(step=1000,l1=.25))
        value['optimizer']=copy.deepcopy(self.reference['optimizer']);value['optimizer']['state'][0]['step']=torch.tensor(1000.)
        ids=self.contract['data']['base30_ids'];rows={r['id']:r for r in self.contract['episodes']}
        rng=np.random.default_rng(886103);trace=[];exposure=dict.fromkeys(ids,0)
        for n in range(1,1001):
            samples=[]
            for e in rng.integers(len(ids),size=4):
                e=int(e);f=int(rng.integers(rows[ids[e]]['frames']));exposure[ids[e]]+=1
                samples.append(dict(episode_id=ids[e],episode_index=e,start_frame=f,branch='uniform'))
            trace.append(dict(update=n,samples=samples))
        value['sampler']=dict(rng=rng.bit_generator.state,sample_trace=trace,exposure=exposure)
        validate_capsule(value,unit,self.identity,self.contract,self.reference,self.value)
        value['sampler']['sample_trace'][0]['samples'][0]['episode_id']='held-out-fixture'
        with self.assertRaisesRegex(ValueError,'sampling stream'):
            validate_capsule(value,unit,self.identity,self.contract,self.reference,self.value)


if __name__=='__main__':unittest.main()
