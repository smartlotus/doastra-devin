"""CPU contract/sampling/denominator checks; does not claim formal execution."""
import copy
import json
from pathlib import Path
import tempfile
from .inputs import PairedSampler, ready, specification,validate_delivery
from .vendor_support import Closed
from .evaluation import units, open_unit, record, analyze, audit_candidates
from research.pusht_act_pool_20261021.portable_unit.manifest import sha
from .legal import METRIC, Candidates, FiniteBoundsRefusal


def reject(call):
    try:
        call()
    except (ValueError, FileExistsError, Closed):
        return
    raise AssertionError('Expected rejection')


def main():
    c=json.loads(Path('plans/act_time_mix_20261021/FORMAL_V1.json').read_text())
    specification(c)
    reject(lambda:ready(Path.cwd(),c))
    # Even legacy-looking fields cannot reinterpret a shard descriptor as tar.
    sharded=dict(transport_schema='doastra.ordered-tar-shards.v1',file_id='descriptor-only',
                 bytes=200,sha256='a'*64,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',
                 descriptor=dict(file_id='descriptor-only'),artifact=dict(format='tar',bytes=2720000000),parts=[])
    try:validate_delivery({},sharded,{},'b'*64)
    except ValueError as exc:assert str(exc).startswith('UNSUPPORTED_ORDERED_TAR_SHARDS:')
    else:raise AssertionError('Descriptor was accepted as a tar')
    reject(lambda:validate_delivery({},dict(transport_schema='unknown'),{},'b'*64))
    reject(lambda:validate_delivery({},dict(descriptor={},parts=[]),{},'b'*64))
    rows=[dict(id=str(i),root=100+i,steps=n,condition=cond) for i,(n,cond) in
          enumerate([(2,'home'),(113,'home'),(3,'target_x_p030'),(17,'target_x_p030')])]
    a,b=PairedSampler(rows,7101),PairedSampler(rows,7101)
    for step in range(250):
        x,y=a.draw(),b.draw(); assert x==y
        assert all(1<=t<rows[e]['steps'] for e,t in x)
        if step==123:
            restored=PairedSampler(rows,7101); restored.restore(json.loads(json.dumps(b.state()))); b=restored
    assert sum(a.exposure)==1000 and a.state()==b.state()
    reject(a.draw)
    bad=copy.deepcopy(a.state());bad['exposure'][0]+=1
    reject(lambda:PairedSampler(rows,7101).restore(bad))
    changed=copy.deepcopy(rows);changed[0]['root']+=1
    reject(lambda:PairedSampler(changed,7101).restore(a.state()))
    import numpy as np
    candidates=Candidates();assert candidates.counts(0)['rate'] is None
    candidates.inspect(np.zeros((6,2)));assert candidates.counts(2)['unexecuted_candidates']==4
    badchunk=np.zeros((6,2));badchunk[3,0]=1.01
    reject(lambda:candidates.inspect(badchunk))
    assert candidates.counts(2)['L']==11 and candidates.counts(2)['T']==12
    nonfinite=np.zeros((6,2));nonfinite[0,1]=float('nan')
    try:candidates.inspect(nonfinite)
    except FloatingPointError:pass
    else:raise AssertionError('Nonfinite must fail')
    assert candidates.counts(2)['T']==18 and candidates.counts(2)['L']==16
    from types import SimpleNamespace
    from .native import episode, Ledger
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'ledger'
        ledger=Ledger(path,'fixture',lambda *a:None)
        ledger.reserve(live_controls=1,live_physics=50)
        for _ in range(7):
            ledger.completed_physics['live']+=1;ledger.confirm_call('live_physics')
        saved=json.loads((path/'NATIVE_BUDGET.json').read_text())
        assert saved['pending']['confirmed']['live_physics']==7 and saved['charged']['live_physics']==50
        reject(lambda:Ledger(path,'fixture',lambda *a:None))
        for _ in range(43):
            ledger.completed_physics['live']+=1;ledger.confirm_call('live_physics')
        ledger.confirm_call('live_controls');ledger.control_commit()
        restored=Ledger(path,'fixture',lambda *a:None)
        assert restored.used['live_controls']==restored.confirmed['live_controls']==1 and restored.sequence==1
        reject(lambda:restored.reserve(live_controls=24000,live_physics=1200000))
        assert json.loads((path/'NATIVE_BUDGET.json').read_text())['charged']['live_controls']==1
    class FakeWorld:
        def __init__(self,initial=False,success_at=1):
            self.live=object(); self.n=0;self.initial=initial;self.success_at=success_at
            self.model=SimpleNamespace(body_pos=np.zeros((2,3)),body_quat=np.zeros((2,4)))
        def reset(self,*args):return self.state()
        def state(self):
            return dict(integration=np.array([self.n],float),target_xy=np.zeros(2),target_yaw=0.,
                        dxy=0. if self.initial or self.n>=self.success_at else .1,yaw_error_deg=0.,joint_state=np.zeros(5))
        def images(self):
            x=np.arange(224*224*3,dtype=np.uint8).reshape(224,224,3)
            return dict(cam_top=x,cam_side=x)
        def step(self,*args):self.n+=1;return self.state()
    unit=dict(id='fixture',root=1,condition='home',arm='C0')
    def invoke(world,chunk):return episode(world,None,{},unit,lambda *a:None,query_fn=lambda *a:(np.zeros((16,2)),chunk,{'input_sha':'fixture'}))
    actual,arrays=invoke(FakeWorld(),np.zeros((6,2)))
    assert actual['status']=='VALID' and actual['success'] and actual['controls']==1 and actual['candidate_metric']['T']==6
    actual,arrays=invoke(FakeWorld(),badchunk)
    assert actual['status']=='VALID_FAILURE' and actual['controls']==0 and actual['candidate_metric']['L']==5
    actual,arrays=invoke(FakeWorld(),nonfinite)
    assert actual['status']=='UNKNOWN' and actual['candidate_metric']['T']==6 and arrays['physical_candidates'].shape==(1,6,2)
    actual,arrays=invoke(FakeWorld(initial=True),np.zeros((6,2)))
    assert actual['status']=='INVALID' and actual['candidate_metric']['T']==0
    tail=np.zeros((16,2));tail[15,1]=np.nan
    w=FakeWorld(success_at=100)
    actual,arrays=episode(w,None,{},unit,lambda *a:None,query_fn=lambda *a:(tail,np.zeros((6,2)),{'input_sha':'fixture'}))
    assert actual['status']=='UNKNOWN' and w.n==0 and np.isnan(arrays['raw_prediction_0000'][15,1])
    class BadIntegration(FakeWorld):
        def state(self):
            x=super().state();x['integration'][0]=np.nan;return x
    actual,arrays=invoke(BadIntegration(),np.zeros((6,2)))
    assert actual['status']=='UNKNOWN' and actual['controls']==0
    for next_chunk,shape in ((badchunk,(16,2)),(nonfinite,(16,2)),(np.empty((0,2)),(1,4,2))):
        calls=[]
        def two_queries(*args):
            calls.append(1)
            return (np.zeros((16,2)),np.zeros((6,2)),dict(input_sha='first')) if len(calls)==1 else (np.zeros(shape),next_chunk,dict(input_sha='second'))
        actual,arrays=episode(FakeWorld(success_at=100),None,{},unit,lambda *a:None,query_fn=two_queries)
        assert len(calls)==2 and actual['controls']==6 and len(actual['query_inputs'])==2
        assert arrays['raw_prediction_0001'].shape==shape and 'initial_cam_top' in arrays and 'initial_target_xy' in arrays
        if shape==(16,2) and np.isfinite(next_chunk).all():
            assert actual['status']=='VALID_FAILURE' and actual['candidate_metric']['T']==12
        else:assert actual['status']=='UNKNOWN'
    fixture=copy.deepcopy(c);fixture['legal_metric']=METRIC
    fixture['development_roots']=list(range(10,16))
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        result=analyze(fixture,folder);assert result['valid']==0 and len(result['rows'])==24
        for i,u in enumerate(units(fixture)):
            open_unit(folder,u)
            reject(lambda:open_unit(folder,u))
            trajectory=folder/(u['id']+'.npz')
            np.savez(trajectory,physical_candidates=np.zeros((1,6,2),np.float32),legal_mask=np.ones((1,6),bool),action_xy=np.zeros((1,2),np.float32))
            r=dict(unit=u,status='VALID',success=u['arm']=='C1',candidate_metric=dict(metric=METRIC,L=6,T=6,executed_vectors=1,unexecuted_candidates=5),trajectory_path=trajectory.name,trajectory_sha256=sha(trajectory),
                   initial_state_sha256=str(u['root'])+u['condition'])
            record(folder,u,r)
        result=analyze(fixture,folder);assert result['status']=='DEVELOPMENT_SIGNAL' and result['valid']==24
        first=json.loads(next(folder.glob('*.RESULT.json')).read_text())
        broken=copy.deepcopy(first);broken['candidate_metric']['L']=5;reject(lambda:audit_candidates(folder,broken))
        broken=copy.deepcopy(first);broken['trajectory_sha256']='0'*64;reject(lambda:audit_candidates(folder,broken))
        broken=copy.deepcopy(first);broken['status']='VALID_FAILURE';reject(lambda:audit_candidates(folder,broken))
        p=next(folder.glob('C1*.RESULT.json'));r=json.loads(p.read_text());r['status']='UNKNOWN';p.write_text(json.dumps(r))
        result=analyze(fixture,folder);assert result['status']=='INCOMPLETE' and len(result['rows'])==24
        assert result['legal']['C1']['T']==72
        assert len(result['common_pair_mask'])==12
    print(json.dumps(dict(status='CPU_FORMAL_LOGIC_PASS',paired_updates_checked=250,windows_per_arm=1000,
                         full_sampler_restore=True,denominator=24,actual_formal_updates=0,native_episodes=0,
                         live_inputs='UNBOUND',legal_metric=METRIC)))


if __name__=='__main__':
    main()
