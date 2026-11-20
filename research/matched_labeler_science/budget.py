"""Finite inherited ledger; no per-substep disk scanning or hidden retries."""
from pathlib import Path
import shutil
import time
from research.matched_labeler.budget import write
from .config import ROOT,PARENT_RUN


class Exhausted(RuntimeError):pass


class Budget:
    def __init__(self,run,contract,clock=time.monotonic):
        self.run=Path(run);self.c=contract;self.clock=clock;self.started=clock()
        self.actual={key:0 for key in contract['call_caps']}
        self.stage='initialization';self.events=[];self.last_storage_check=-1e9
        self.actual_python_steps=dict(live=0,trial=0)
        self.pending_trial=None

    def tick(self,storage=False):
        elapsed=self.clock()-self.started
        if elapsed>=self.c['worker_compute_wall_cap_s']:raise Exhausted('Finite science wall cap reached')
        if (ROOT/'STOP').exists() or (self.run/'STOP').exists():raise InterruptedError('STOP at counted control/trial boundary; no replay')
        if storage or elapsed-self.last_storage_check>=20:
            size=sum(p.stat().st_size for p in self.run.rglob('*') if p.is_file())+self.c['parent_retained_bytes']
            if size>self.c['output_cap_bytes'] or shutil.disk_usage(ROOT).free<self.c['disk_floor_bytes']:
                raise Exhausted('Inherited output/free-disk cap')
            self.last_storage_check=elapsed

    def reserve(self,**amounts):
        self.tick()
        for key,value in amounts.items():
            if type(value) is not int or value<0 or key not in self.actual:raise ValueError('Invalid reservation')
            if self.actual[key]+value>self.c['call_caps'][key]:raise Exhausted('Inherited call cap: '+key)
        for key,value in amounts.items():self.actual[key]+=value
        self.events.append(dict(ordinal=len(self.events),stage=self.stage,amounts=amounts,elapsed_s=self.clock()-self.started))
        self.persist('RUNNING')

    def charge(self,key,count=1):self.reserve(**{key:count})

    def live_step(self):
        self.reserve(live_controls=1,live_physics=50)
        return self.actual_python_steps['live']

    def begin_trial(self,key,length):
        if self.pending_trial is not None:raise RuntimeError('Uncommitted trial cannot be replayed')
        if not 1<=length<=429:raise ValueError('Unbounded trial path')
        self.reserve(candidate_attempts=1,native_copies=1,trial_controls=length,trial_physics=length*50)
        self.pending_trial=dict(key=key,reserved_controls=length,substep_start=self.actual_python_steps['trial'])
        self.persist('RUNNING')

    def finish_trial(self):
        pending=self.pending_trial
        if pending is None or self.actual_python_steps['trial']-pending['substep_start']!=pending['reserved_controls']*50:
            raise RuntimeError('Actual trial substeps do not cover precharged work')
        self.pending_trial=None
        self.persist('RUNNING')

    def persist(self,status):
        remaining={key:limit-self.actual.get(key,0) for key,limit in self.c['parent_remaining'].items()}
        write(self.run/'BUDGET.json',dict(status=status,contract_digest=self.c['digest'],stage=self.stage,
            actual=self.actual,actual_python_substeps=self.actual_python_steps,pending_trial=self.pending_trial,
            elapsed_worker_s=self.clock()-self.started,parent_actual=self.c['parent_actual'],
            parent_remaining_after_science=remaining,parent_total_wall_s=4200,engineering_reservation_s=600,
            science_total_time_reservation_s=3600,source_and_audit_reserved_s=60,worker_cap_s=3500,
            semantics='All attempts precharged; incomplete controls remain charged; no refund/replay; actual Python mj_step counts separate'),True)
