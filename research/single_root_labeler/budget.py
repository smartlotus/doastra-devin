"""Reserved/confirmed/unknown generations and per-control immutable evidence."""
from pathlib import Path
import hashlib
import shutil
import time
from research.bounded_evidence_io import write_json as write
from research.transactional_call_ledger import CallLedger
from research.matched_labeler.packet import dump
from .config import ROOT


class Exhausted(RuntimeError):pass


class Budget:
    GENERATION=dict(generations=1,cnn_forwards=1,unet_forwards=100,torch_randn_calls=100,
                    denoising_steps=100,scheduler_set_timesteps=1)
    def __init__(self,run,contract,clock=time.monotonic):
        self.run=Path(run);self.c=contract;self.clock=clock;self.started=clock()
        self.actual={k:0 for k in contract['call_caps']};self.stage='initialization';self.events=[]
        self.actual_python_steps=dict(live=0,trial=0);self.pending_trial=None;self.last_storage_check=-1e9
        self.generations=CallLedger(self.run/'generation_transactions',{k:contract['call_caps'][k] for k in self.GENERATION},'generation-owner')
        self.controls=CallLedger(self.run/'control_transactions',{k:contract['call_caps'][k] for k in ('live_controls','live_physics')},'control-owner')
        self.generation_active=False;self.active_generation_id=None;self.active_control_id=None
        self.control_hash='0'*64

    def tick(self,storage=False):
        elapsed=self.clock()-self.started
        if elapsed>=self.c['worker_compute_wall_cap_s']:raise Exhausted('New1340s worker cap reached')
        if (ROOT/'STOP').exists() or (self.run/'STOP').exists():raise InterruptedError('STOP; no automatic replay')
        if storage or elapsed-self.last_storage_check>=20:
            size=sum(p.stat().st_size for p in self.run.rglob('*') if p.is_file())
            if size>self.c['output_cap_bytes'] or size+self.c['parent_retained_bytes']>1024**3 or shutil.disk_usage(ROOT).free<self.c['disk_floor_bytes']:
                raise Exhausted('New or cumulative output/disk cap')
            self.last_storage_check=elapsed

    def reserve(self,**amounts):
        self.tick()
        if self.generations.failed or self.controls.failed:raise RuntimeError('Persistence failure stops all dependent science')
        for key,value in amounts.items():
            if type(value) is not int or value<0 or key not in self.actual:raise ValueError('Invalid budget reservation')
            if self.actual[key]+value>self.c['call_caps'][key]:raise Exhausted('New bounded cap: '+key)
        for key,value in amounts.items():self.actual[key]+=value
        self.events.append(dict(ordinal=len(self.events),stage=self.stage,amounts=amounts,elapsed_s=self.clock()-self.started))
        self.persist('RUNNING')

    def charge(self,key,count=1):
        if key in self.GENERATION:
            if not self.generation_active:raise RuntimeError('Model subcall outside a durable generation reservation')
            self.generations.confirm_call(key,count)
        else:self.reserve(**{key:count})

    def begin_generation(self):
        if self.generation_active:raise RuntimeError('Nested generation')
        self.tick()
        tx=self.generations.reserve(self.GENERATION,self.stage)
        self.generation_active=True;self.active_generation_id=tx
        self.reserve(**self.GENERATION)

    def finish_generation(self):
        tx=self.active_generation_id
        row=self.generations.commit(tx)
        self.generation_active=False;self.active_generation_id=None
        if row['status']!='COMPLETE_CONFIRMED':raise RuntimeError('Generation subcall graph incomplete; no refund')
        self.persist('RUNNING')

    def abort_generation(self):
        if self.generation_active and not self.generations.failed:
            self.generations.commit(self.active_generation_id,complete=False)
        self.generation_active=False

    def live_step(self):
        if self.active_control_id is not None:raise RuntimeError('Prior native control not committed')
        self.tick();self.active_control_id=self.controls.reserve(dict(live_controls=1,live_physics=50),self.stage)
        self.reserve(live_controls=1,live_physics=50)
        return self.actual_python_steps['live']

    def commit_control(self,record):
        tx=self.active_control_id
        if tx is None:raise RuntimeError('Control without reservation')
        record=dict(record,transaction_id=tx,previous_control_hash=self.control_hash)
        stem=self.run/'control_journal'/('control_'+str(tx).zfill(6))
        identity=dump(stem,record)
        self.controls.confirm_call('live_controls');self.controls.confirm_call('live_physics',50)
        self.controls.commit(tx);self.active_control_id=None;self.control_hash=identity
        self.persist('RUNNING')

    def begin_trial(self,key,length):
        if self.pending_trial is not None:raise RuntimeError('Pending trial cannot replay')
        if not 1<=length<=429:raise ValueError('Unbounded candidate path')
        self.reserve(candidate_attempts=1,native_copies=1,trial_controls=length,trial_physics=length*50)
        self.pending_trial=dict(key=key,reserved_controls=length,substep_start=self.actual_python_steps['trial'])
        self.persist('RUNNING')

    def finish_trial(self):
        pending=self.pending_trial
        if pending is None or self.actual_python_steps['trial']-pending['substep_start']!=pending['reserved_controls']*50:raise RuntimeError('Actual trial call count mismatch')
        self.pending_trial=None;self.persist('RUNNING')

    def persist(self,status):
        def summary(ledger):
            state=ledger.state;pending=state['pending']
            confirmed=dict(state['confirmed'])
            if pending:
                for k,n in pending['confirmed'].items():confirmed[k]+=n
            return dict(charged=state['charged'],confirmed=confirmed,
                unknown={k:n-confirmed[k] for k,n in state['charged'].items()},pending_id=pending['id'] if pending else None,
                last_committed_transaction_id=state['last_committed_transaction_id'],durable_pending=bool(pending))
        write(self.run/'BUDGET.json',dict(status=status,contract_digest=self.c['digest'],stage=self.stage,
            actual=self.actual,actual_python_substeps=self.actual_python_steps,pending_trial=self.pending_trial,
            elapsed_worker_s=self.clock()-self.started,generation_accounting=summary(self.generations),control_accounting=summary(self.controls),
            historical_costs=self.c['historical_costs'],new_caps=self.c['call_caps'],new_total_supervised_cap_s=1800,
            semantics='actual contains charged attempts; exact completed calls only confirmed. Unknown remains charged; no replay/refund.'),replace=True)

    def close(self):
        self.generations.close();self.controls.close()
