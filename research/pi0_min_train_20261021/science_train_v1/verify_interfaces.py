"""Synthetic state-machine fixtures only: no model, optimizer or cloud is invoked."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import tempfile
from .state import SYNTHETIC,REAL,Checkpoints,validate,digest,learning_rate,finish_pending_pause
from .engine import run
from .caller import admitted_data,validate_base_rows
from research.pi0_min_train_20261021.core import sha
from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import Sampler,validate_selection


IDENTITY=dict(data_manifest_sha256=digest({'synthetic':'not a dataset'}),
              stats_sha256=digest({'synthetic_stats':True}),base_sha256=digest('synthetic'),
              source_sha256=digest('synthetic_interface'),recipe_sha256=digest('fixed250'))


class SyntheticData:
    def __init__(self):
        self.sampler=Sampler([dict(condition='home',steps=7),dict(condition='target_x_p030',steps=11)],7101)
    def next_raw(self):
        ep,t=self.sampler.draw(1)[0];return (ep,t),dict(synthetic_episode=ep,anchor=t)
    def state(self):return dict(manifest_sha256=IDENTITY['data_manifest_sha256'],sampler=self.sampler.state())
    def restore(self,value):self.sampler.restore(value['sampler'])


class SyntheticBackend:
    execution_kind=SYNTHETIC
    def __init__(self,fail_at=None):self.n=0;self.value=0.;self.fail_at=fail_at
    def update(self,raw,lr,event):
        event('synthetic_interface_call',number=self.n+1)
        if self.n+1==self.fail_at:raise RuntimeError('Synthetic interrupted interface call')
        self.n+=1;self.value+=(raw[0]+raw[1]+1)*lr
        return dict(synthetic=True,value=self.value)
    def snapshot(self):
        return dict(parameters={'synthetic_counter':self.value},parameter_order=['synthetic_counter'],
                    optimizer={'synthetic_number':self.n},rng={'synthetic':True},
                    frozen_hashes={'synthetic':True},precision='SYNTHETIC_NO_TENSOR',scaler=None)
    def restore(self,saved):
        self.value=saved['parameters']['synthetic_counter'];self.n=saved['optimizer']['synthetic_number']


class SyntheticProvider:
    execution_kind=SYNTHETIC
    def __init__(self,root,fail=False):self.root=Path(root);self.root.mkdir();self.fail=fail
    def commit(self,path,role):
        if self.fail:raise OSError('Injected local fixture persistence failure, not a provider call')
        out=self.root/sha(path)
        if not out.exists():shutil.copyfile(path,out)
        return dict(tier='SYNTHETIC_LOCAL_COPY_SHA256',sha256=sha(out),bytes=out.stat().st_size)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    checks=[]
    with tempfile.TemporaryDirectory(prefix='pi0_synthetic_interfaces_') as directory:
        root=Path(directory)
        provider=SyntheticProvider(root/'baseline-provider')
        store=Checkpoints(root/'baseline-checkpoints',IDENTITY,SYNTHETIC,provider)
        b=SyntheticBackend();d=SyntheticData();r=run(root/'baseline',b,d,store)
        assert r['actual_optimizer_updates']==0 and r['synthetic_updates']==250
        continuous=store.load(r['checkpoint_receipt'])
        assert set(p.stem for p in (root/'baseline-checkpoints').glob('*.pt'))=={'step000','step125','step250'}
        assert abs(learning_rate(1)-1e-6)<1e-18 and learning_rate(25)==2.5e-5 and learning_rate(250)==2.5e-6
        checks.append('fixed250 driver and0/125/250 save positions, no actual training')
        provider=SyntheticProvider(root/'pause-provider');s=Checkpoints(root/'pause-checkpoints',IDENTITY,SYNTHETIC,provider)
        b=SyntheticBackend();d=SyntheticData();paused=run(root/'pause',b,d,s,stop_requested=lambda:b.n==17)
        assert paused['status']=='PAUSED_DURABLE'
        resumed=run(root/'resume',SyntheticBackend(),SyntheticData(),s,resume=root/'pause/RESULT.json')
        end=s.load(resumed['checkpoint_receipt'])
        assert end['backend']==continuous['backend'] and end['data_state']==continuous['data_state']
        assert resumed['synthetic_updates']==233 and resumed['actual_optimizer_updates']==0
        try:run(root/'duplicate-resume',SyntheticBackend(),SyntheticData(),s,resume=root/'pause/RESULT.json')
        except FileExistsError:pass
        else:raise AssertionError('Same pause claimed twice')
        checks.append('explicit safe17-boundary resume equals continuous synthetic state,233 continuation calls')
        bad=copy.deepcopy(end);bad['identity']['stats_sha256']=digest('wrong stats')
        for value,kind in [(bad,SYNTHETIC),(end,REAL)]:
            try:validate(value,IDENTITY,kind)
            except ValueError:pass
            else:raise AssertionError('Wrong stats or synthetic-as-real accepted')
        bad=copy.deepcopy(end);bad['schedule']['next_update']=250
        try:validate(bad,IDENTITY,SYNTHETIC)
        except ValueError:pass
        else:raise AssertionError('Wrong schedule accepted')
        checks.append('stats identity, schedule, and synthetic-to-real rejected')
        provider=SyntheticProvider(root/'pending-provider',fail=True);s=Checkpoints(root/'pending-checkpoints',IDENTITY,SYNTHETIC,provider)
        b=SyntheticBackend()
        try:run(root/'pending',b,SyntheticData(),s)
        except OSError:pass
        else:raise AssertionError('Failed persistence accepted')
        assert b.n==0 and not list((root/'pending-checkpoints').glob('*.COMMITTED.json'))
        path=root/'pending-checkpoints/step000.pt';before=sha(path);provider.fail=False
        finish_pending_pause(root/'pending/FAILED.json',path,s,root/'recovered-pause.json')
        assert sha(path)==before and b.n==0
        checks.append('failed persistence retains local bytes; finish uploads only,zero compute')
        provider=SyntheticProvider(root/'broken-provider');s=Checkpoints(root/'broken-checkpoints',IDENTITY,SYNTHETIC,provider)
        b=SyntheticBackend(fail_at=5)
        try:run(root/'broken',b,SyntheticData(),s)
        except RuntimeError:pass
        else:raise AssertionError('Interrupted update accepted')
        assert json.loads((root/'broken/FAILED.json').read_text())['status']=='UNKNOWN_IN_FLIGHT_NO_AUTOMATIC_REPLAY'
        assert list((root/'broken-checkpoints').glob('*.pt'))==[root/'broken-checkpoints/step000.pt']
        try:run(root/'forbidden-resume',SyntheticBackend(),SyntheticData(),s,resume=root/'broken/FAILED.json')
        except ValueError:pass
        else:raise AssertionError('UNKNOWN automatically resumed')
        checks.append('mid-update interruption creates no false checkpoint and cannot auto-resume')
        synthetic=root/'synthetic-manifest';synthetic.mkdir()
        (synthetic/'manifest.json').write_text(json.dumps({'synthetic':True,'schema':'doastra.round2.portable.v1'}))
        try:admitted_data(synthetic,sha(synthetic/'manifest.json'))
        except ValueError:pass
        else:raise AssertionError('Synthetic dataset admitted')
        # Use the actual mainline schema/validator for negative interface cases;
        # never fabricate ACCEPTED source receipts or a successful formal96 pool.
        e=json.loads(Path('plans/pusht_act_pool_20261021/RECIPE_PROPOSAL.json').read_text())
        m=dict(line_id='mainline_pusht',experiment=e,data=dict(small_episode_ids=list(range(24)),
          large_episode_ids=list(range(96)),normalization_fit_ids=list(range(24)),normalization_sha256=digest('wrong')),stats={})
        try:validate_selection(m)
        except ValueError as ex:assert 'Statistics content' in str(ex)
        else:raise AssertionError('Wrong common stats accepted')
        m['data']['small_episode_ids']=list(range(23))
        try:validate_selection(m)
        except ValueError as ex:assert 'nested' in str(ex)
        else:raise AssertionError('Wrong nested pool accepted')
        checks.append('actual mainline schema rejects wrong statistics and23/96 pool; synthetic dataset rejected')
    sources={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    value=dict(status='SYNTHETIC_LOCAL_INTERFACE_CHECKS_PASS',checks=checks,source_sha256=sources,
               actual_model_loads=0,actual_optimizer_updates=0,actual_neural_forwards=0,
               actual_provider_calls=0,formal96_data_created=False,formal96_data_consumed=False)
    with Path(a.output).open('x',encoding='utf8') as f:json.dump(value,f,indent=2)
    print(json.dumps(value))

if __name__=='__main__':main()
