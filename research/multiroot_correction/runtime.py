"""Small campaign ledger over existing owner and atomic-unit primitives."""
from pathlib import Path
import time
from research.skill_recovery import common
from .storage import check as check_space

class Paused(RuntimeError):pass
class Exhausted(RuntimeError):pass
class UnknownWork(RuntimeError):pass

class Ledger:
    def __init__(self,run,c,clock=time.monotonic,wall=time.time):
        self.run=Path(run);self.c=c;self.path=self.run/'budget_ledger.json';self.clock=clock;self.wall=wall;self.last=clock()
        self.state=common.read_json(self.path) if self.path.exists() else dict(contract_digest=c['digest'],caps=c['caps'],
            spent_seconds=0.,session_open=False,phase='source',phase_started=0.,phase_seconds={},
            used={k:0 for k in c['caps']},phase_used={p:{} for p in c['phase_caps']},
            actual_live_controls=0,committed={},model_attempts={m:0 for m in c['models']},
            pending_live=None,pending_forward=None,pending_external=None)
        s=self.state
        if s['contract_digest']!=c['digest'] or s['caps']!=c['caps']:raise ValueError('cumulative identity changed')
        if s['session_open']:
            gap=wall()-s['last_wall']
            if gap<0:raise ValueError('wall clock moved backward')
            s['spent_seconds']+=gap
        s['session_open']=True;self.save()
    def save(self):
        now=self.clock();self.state['spent_seconds']+=max(0.,now-self.last);self.last=now
        self.state['last_wall']=self.wall();common.write_json(self.path,self.state)
    def close(self):self.state['session_open']=False;self.save()
    def phase(self,name):
        self.save();s=self.state
        if name not in self.c['phase_seconds']:raise ValueError('unknown phase')
        if name!=s['phase']:
            s['phase_seconds'][s['phase']]=s['phase_seconds'].get(s['phase'],0.)+s['spent_seconds']-s['phase_started']
            s['phase']=name;s['phase_started']=s['spent_seconds'];self.save()
        self.boundary()
    def boundary(self):
        self.save();s=self.state
        if s['spent_seconds']>=self.c['seconds_cap']:raise Exhausted('whole campaign time cap')
        if s['phase_seconds'].get(s['phase'],0.)+s['spent_seconds']-s['phase_started']>=self.c['phase_seconds'][s['phase']]:raise Exhausted('phase time cap')
        if (self.run/'STOP').exists() or (common.ROOT/'STOP').exists():raise Paused('STOP at durable model/H6/trial boundary')
        check_space(self.run,self.c)
    def _reserve(self,amounts,pending=None,model=None):
        s=self.state;p=s['phase']
        for n,v in amounts.items():
            if n not in s['caps'] or type(v) is not int or v<0:raise ValueError('invalid reservation')
            if s['used'][n]+v>s['caps'][n]:raise Exhausted(n+' campaign cap')
            cap=self.c['phase_caps'][p].get(n)
            if cap is not None and s['phase_used'][p].get(n,0)+v>cap:raise Exhausted(n+' phase cap')
        for n,v in amounts.items():
            s['used'][n]+=v;s['phase_used'][p][n]=s['phase_used'][p].get(n,0)+v
        if pending is not None:s[pending[0]]=pending[1]
        if model is not None:s['model_attempts'][model]+=1
        self.save()
    def reserve(self,**amounts):self._reserve(amounts)
    def begin_live(self,key,start,take,stage):
        self.boundary();s=self.state
        if s['pending_live'] is not None or not 1<=take<=6:raise UnknownWork('unresolved or oversized physical chunk')
        self._reserve(dict(live_controls=take,live_substeps=50*take,rendered_pairs=take),
            ('pending_live',dict(key=key,start=start,take=take,stage=stage)))
    def finish_live(self):
        p=self.state['pending_live']
        if p is None:return
        u=common.episode_unit(self.run,p['stage'],p['key'])
        if u is None or u[0].get('contract_digest')!=self.state['contract_digest']:
            raise UnknownWork('unknown uncommitted physical work; no free replay')
        n=u[0]['controls']
        if not 1<=n<=p['take'] or u[0]['start_step']!=p['start']:raise UnknownWork('physical receipt does not cover reservation')
        self.state['actual_live_controls']+=n;self.state['committed'][p['key']]=n
        self.state['pending_live']=None;self.save()
    def begin_forward(self,stage,key,resource,identity):
        self.boundary();self.finish_forward()
        self._reserve({resource:1},('pending_forward',dict(stage=stage,key=key,identity=identity)))
    def finish_forward(self):
        p=self.state['pending_forward']
        if p is None:return
        u=common.episode_unit(self.run,p['stage'],p['key'])
        if u is None or any(u[0].get(k)!=v for k,v in p['identity'].items()):
            raise UnknownWork('unknown uncommitted forward; no resampling')
        self.state['pending_forward']=None;self.save()
    def begin_external(self,stage,key,amounts):
        self.boundary();self.finish_external()
        self._reserve(amounts,('pending_external',dict(stage=stage,key=key)))
    def finish_external(self):
        p=self.state['pending_external']
        if p is None:return
        u=common.episode_unit(self.run,p['stage'],p['key'])
        if u is None or u[0].get('contract_digest')!=self.state['contract_digest']:
            raise UnknownWork('unknown external native trial; no replay')
        self.state['pending_external']=None;self.save()
    def update(self,model):
        self.boundary()
        if self.state['model_attempts'][model]>=self.c['optimizer_attempts_per_model']:raise Exhausted('model update attempt cap')
        self._reserve(dict(optimizer_attempts=1),model=model)
    def reconcile(self):self.finish_live();self.finish_forward();self.finish_external()

def state(run,status,c,**extra):common.write_json(Path(run)/'PIPELINE_STATE.json',dict(status=status,contract_digest=c['digest'],**extra))
