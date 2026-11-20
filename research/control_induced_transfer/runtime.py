"""Task work ledger over the existing project owner/atomic-unit protocol."""
from pathlib import Path
import time
import numpy as np
from research.skill_recovery import common
from research.rotation_reference.runner import arrays_digest,query_data
from research.teacher_state_effect.branch import integration


class Paused(RuntimeError):pass
class Exhausted(RuntimeError):pass


def commit(run,stage,key,row,arrays):
    old=common.episode_unit(run,stage,key)
    if old is not None:
        if old[0]!=row or set(old[1])!=set(arrays) or any(not np.array_equal(old[1][k],v) for k,v in arrays.items()):
            raise ValueError('committed work changed; preserve original unit')
        return old
    common.episode_unit(run,stage,key,row=row,arrays=arrays)
    return common.episode_unit(run,stage,key)


class Ledger:
    def __init__(self,run,identity,caps):
        self.run=Path(run);self.path=self.run/'budget_ledger.json';self.last=time.monotonic()
        self.state=common.read_json(self.path) if self.path.exists() else {
            'contract_digest':identity,'caps':caps,'spent_seconds':0.,'controls':0,'resets':0,
            'restores':0,'queries':0,'attempts':{},'pending_query':None,'time_is_advisory':True}
        if self.state['contract_digest']!=identity or self.state['caps']!=caps:raise ValueError('ledger identity drift')
    def save(self):
        now=time.monotonic();self.state['spent_seconds']+=now-self.last;self.last=now
        common.write_json(self.path,self.state)
    def boundary(self):
        self.save()
        if (self.run/'STOP').exists() or (common.ROOT/'STOP').exists():raise Paused('manual STOP at committed work-unit boundary')
    def reserve(self,kind):
        if kind not in ('controls','resets','restores','queries'):raise ValueError('unknown scientific resource')
        if self.state[kind]>=self.state['caps'][kind]:raise Exhausted(kind+' scientific cap exhausted')
        self.state[kind]+=1;self.save()
    def begin(self,key):
        self.boundary();n=self.state['attempts'].get(key,0)
        if n>=2:raise Exhausted('fixed two-attempt unit allowance exhausted')
        self.state['attempts'][key]=n+1;self.save()
    def reconcile_pending(self):
        p=self.state['pending_query']
        if p is None:return
        saved=common.episode_unit(self.run,'queries',p['key'])
        if saved is None or saved[0]!=p['row']:raise ValueError('unknown uncommitted prediction; preserve run without resampling')
        self.state['pending_query']=None;self.save()


def prediction(run,ledger,student,backend,window,key,endpoint_sha,camera_rule=None):
    raw=query_data(window);native=integration(backend)
    identity={'key':key,'endpoint_sha256':endpoint_sha,'input_sha256':arrays_digest(raw),
              'native_sha256':arrays_digest({'integration':native}),'step':int(backend.env.current_step)}
    if camera_rule is not None:
        from research.perception_lifecycle.probe import camera_stats
        cameras=[{name:camera_stats(frame[name],camera_rule) for name in ('cam_top','cam_side')} for frame in window]
        if not all(v['healthy'] for frame in cameras for v in frame.values()):raise ValueError('camera health failure is technical invalidity, not policy failure')
        identity.update(contract_digest=ledger.state['contract_digest'],camera_receipts=cameras)
    ledger.reconcile_pending();saved=common.episode_unit(run,'queries',key)
    if saved is None:
        ledger.reserve('queries');row=dict(identity,attempt=ledger.state['queries'])
        ledger.state['pending_query']={'key':key,'row':row};ledger.save()
        value=np.asarray(student.predict(window))
        if value.shape!=(6,2) or value.dtype!=np.float32 or not np.isfinite(value).all():raise ValueError('finite physical float32 H6 required')
        if not np.array_equal(integration(backend),native):raise ValueError('policy inference mutated physical state')
        common.episode_unit(run,'queries',key,row=row,arrays=dict(raw,prediction=value.copy(),pre_integration=native.copy()))
        ledger.reconcile_pending();saved=common.episode_unit(run,'queries',key)
    row,a=saved
    if (any(row[k]!=v for k,v in identity.items()) or any(not np.array_equal(a[k],v) for k,v in raw.items())
        or not np.array_equal(a['pre_integration'],native) or a['prediction'].shape!=(6,2)
        or a['prediction'].dtype!=np.float32 or not np.isfinite(a['prediction']).all()):
        raise ValueError('cached prediction input/state/endpoint differs')
    return a['prediction'].copy()
