"""Durable pre-reservations and completed physics; bounded native trial work."""
import shutil
import time
from pathlib import Path
from research.bounded_evidence_io import write_json as write
from research.transactional_call_ledger import CallLedger
from .config import ROOT


class ResourceCensored(RuntimeError):pass


class Budget:
    def __init__(self,run,c,clock=time.monotonic):
        self.run=Path(run);self.c=c;self.clock=clock;self.started=clock();self.phase='qualification'
        self.science_start=None;self.used={key:0 for key in c['caps']};self.events=[]
        self.completed_physics=dict(live=0,trial=0,replay=0);self.last_size=-1e9;self.trial_pending=None
        self.trial_lane=0;self.tx=CallLedger(self.run/'native_transactions',c['caps'],'sole-native-owner')

    def tick(self):
        elapsed=self.clock()-self.started
        if self.c['inherited_preparation_s']+time.time()-self.c['v2_preparation_start_unix']>=2220:raise ResourceCensored('Cumulative runtime leaves required180s audit allocation')
        if elapsed>=self.c['worker_self_cap_s']:raise ResourceCensored('Worker finite total cap')
        if self.phase=='qualification' and (elapsed>=60 or time.time()-self.c['v2_preparation_start_unix']>=100):raise ResourceCensored('Preparation/qualification allocation exhausted')
        if self.science_start is not None and self.clock()-self.science_start>=1750:raise ResourceCensored('1750second scientific stage allocation exhausted')
        if (ROOT/'STOP').exists() or (self.run/'STOP').exists():raise InterruptedError('STOP at pre-reservation boundary; no replay')
        if elapsed-self.last_size>=15:
            if sum(p.stat().st_size for p in self.run.rglob('*') if p.is_file())>=self.c['output_cap_bytes'] or shutil.disk_usage(ROOT).free<self.c['free_floor_bytes']:
                raise ResourceCensored('Output or free space cap')
            self.last_size=elapsed

    def reserve(self,**amounts):
        self.tick()
        if any(self.used[k]+v>self.c['caps'][k] for k,v in amounts.items()):raise ResourceCensored('Finite cap:'+str(amounts))
        txid=self.tx.reserve(amounts,self.phase)
        for key,value in amounts.items():self.used[key]+=value
        self.events.append(dict(attempt_ordinal=len(self.events),id=txid,phase=self.phase,amounts=amounts,elapsed_s=self.clock()-self.started))
        self.txid=txid;self.persist('RUNNING')
        return txid

    def commit(self,amounts):
        for key,value in amounts.items():self.tx.confirm_call(key,value)
        self.tx.commit(self.txid);self.persist('RUNNING')

    def charge(self,key,count=1):
        self.tick()
        if self.tx.failed:raise RuntimeError('Persistence failure stops dependent native actions')
        if self.used[key]+count>self.c['caps'][key]:raise ResourceCensored('Finite attempt cap:'+key)
        self.used[key]+=count
        self.events.append(dict(attempt_ordinal=len(self.events),phase=self.phase,amounts={key:count},elapsed_s=self.clock()-self.started))
        self.persist('RUNNING')

    def begin_trial(self,key,length):
        if self.trial_pending is not None:raise RuntimeError('Unresolved trial cannot be repeated')
        if not 1<=length<=429:raise ValueError('Unbounded trial path')
        amounts=dict(candidates=1,candidate_restores=1,trial_controls=length,trial_physics=length*50)
        self.reserve(**amounts);self.trial_pending=dict(key=key,amounts=amounts,start=self.completed_physics['trial']);self.trial_lane=0

    def finish_trial(self):
        p=self.trial_pending
        if p is None or self.completed_physics['trial']-p['start']!=p['amounts']['trial_physics']:raise ValueError('Actual trial count differs')
        self.commit(p['amounts']);self.trial_pending=None

    def persist(self,status):
        state=self.tx.state;p=state['pending'];confirmed=dict(state['confirmed'])
        if p:
            for key,value in p['confirmed'].items():confirmed[key]+=value
        write(self.run/'BUDGET.json',dict(status=status,contract_digest=self.c['digest'],phase=self.phase,
            used=self.used,confirmed=confirmed,unknown={key:value-confirmed[key] for key,value in state['charged'].items()},
            pending=p,completed_physics=self.completed_physics,elapsed_s=self.clock()-self.started,
            science_elapsed_s=self.clock()-self.science_start if self.science_start else None,
            historical_costs=self.c['historical_costs'],semantics='Precharged attempted calls remain charged. Physics confirmed only after saved control/trial. Pending never replayed.'),replace=True)

    def close(self):self.tx.close()
