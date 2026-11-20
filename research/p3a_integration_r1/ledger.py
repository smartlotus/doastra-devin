"""One owner, finite per-stage clocks and no native UNKNOWN replay."""
from pathlib import Path
import time
from research.matched_labeler.budget import read
from .io import write
ROOT=Path(__file__).resolve().parents[2]
from . import io


class StageClosed(RuntimeError):pass
class Paused(RuntimeError):pass


class Ledger:
    def __init__(self,c,resume=False,run=None):
        run=Path(run);self.store=io.STORE;self.c=c;self.run=run;self.path=run/'BUDGET.json';self.anchor=time.monotonic();self.phase='preparation';self.last_persist=0.
        if self.path.exists():
            self.s=read(self.path)
            if self.s.get('runtime_revision')!='p3a-integration-r1':raise RuntimeError('Old runtime cannot resume through new code')
            if not resume or self.s['status']!='PAUSED' or self.s['pending'] or self.s['contract_digest']!=c['digest']:raise RuntimeError('Only exactcleanPAUSED training/eval boundary canresume')
            self.phase=self.s['phase']
        else:
            if resume:raise RuntimeError('No run toresume')
            self.s=dict(runtime_revision='p3a-integration-r1',contract_digest=c['digest'],status='RUNNING',phase='preparation',spent_s={key:0. for key in c['stage_caps_s']},
                pending=None,completed_models={},evaluation_completed={},cursor=None,updates=0,sampled_windows=0,sessions=0,
                model_constructions=0,eval_model_constructions=0,eval_environment_constructions=0,
                evaluation_controls=0,evaluation_physics=0,evaluation_renders=0)
            self.s['spent_s']['preparation']=max(0,time.time()-c['start_wall'])
            self.s['spent_s']['original_preparation']=c['inherited_preparation_s']
        self.persist()
    def persist(self):write(self.path,self.s,replace=True);self.last_persist=time.monotonic()
    def tick(self,force=False):
        now=time.monotonic();self.s['spent_s'][self.phase]+=max(0,now-self.anchor);self.anchor=now
        if self.s['spent_s'][self.phase]>=self.c['stage_caps_s'][self.phase] or sum(self.s['spent_s'].values())>=self.c['total_s']:
            self.persist();raise StageClosed('Finitephase/totalactivitybudgetexhausted')
        if force or now-self.last_persist>=5:self.persist()
    def enter(self,phase):
        self.tick(True);self.store.register(self.run/'STOP');self.store.reconcile()
        self.phase=phase;self.s['phase']=phase;self.anchor=time.monotonic();self.persist()
    def storage(self,temp=0,raw_temp=0):
        return self.store.capacity(temp,raw_temp)
    def stopping(self):return (ROOT/'STOP').exists() or (self.run/'STOP').exists()
    def reserve(self,key,**counts):
        self.tick()
        if self.s['pending']:raise RuntimeError('PendingworkUNKNOWN,no replay')
        self.s['pending']=dict(key=key,counts=counts)
        for name,value in counts.items():self.s[name]=self.s.get(name,0)+value
        self.persist()
    def commit(self):self.s['pending']=None;self.tick(True)
    def require_clean_pause(self):
        if self.stopping():
            if self.s['pending'] is not None:raise RuntimeError('Cannot pause with UNKNOWN pending work')
            self.s['status']='PAUSED';self.persist();raise Paused('Clean completed work boundary; namedresume only')
