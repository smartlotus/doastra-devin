"""Registered attempts using the qualified primitive, without neural calls.

Pause is honored between complete attempts. An interrupted attempt is UNKNOWN
and must never be repeated. This module does not grant launch authority.
"""
import hashlib
from pathlib import Path
import numpy as np
from .evidence import write,ledger_factory
import time
from research.transactional_call_ledger import CallLedger
from research.matched_labeler.budget import read
from research.matched_labeler.packet import dump
from research.standard_reset_labeler.world import World
from research.standard_reset_labeler.rules import TaskHold,replay_errors
from research.p3a_data_scale.config import RUN
from .ledger import StageClosed


class CollectionBudget:
    def __init__(self,folder,c,parent):
        self.run=Path(folder);self.c=c;self.parent=parent;self.phase='collection'
        self.path=self.run/'NATIVE_BUDGET.json';self.run.mkdir(parents=True,exist_ok=True)
        self.used={k:0 for k in c['collection_native_caps']}
        self.completed_physics=dict(live=0,trial=0,replay=0)
        self.trial_pending=None;self.unit_trial=0;self.unit_key=None
        if self.path.exists():
            old=read(self.path)
            if old['pending'] is not None:raise RuntimeError('Native pending UNKNOWN cannot resume')
            self.used=old['used'];self.completed_physics=old['completed_physics']
        self.tx=ledger_factory(self.run/'native_transactions',c['collection_native_caps'],'minimal-json-qualified-owner')
        if self.tx.failed or self.tx.state['pending'] is not None:
            self.tx.close();raise RuntimeError('Native transaction UNKNOWN cannot resume')

    def begin_unit(self,key):
        if self.tx.state['pending'] is not None:raise RuntimeError('Pending native work')
        self.unit_trial=0;self.unit_key=key

    def tick(self):self.parent.tick()

    def dump(self,path,data):
        # Every packet has <=1001 states or one224RGBpair. The conservative
        # 16MiB bound is checked from its encoded arrays before writing.
        from research.matched_labeler.packet import encode,canonical
        node,arrays=encode(data)
        bound=sum(a.nbytes+8192 for a in arrays.values())+len(canonical(node).encode())+65536
        self.parent.storage(temp=bound,raw_temp=bound)
        return self.parent.store.dump(path,data)

    def charge(self,key,count=1):
        self.tick()
        if self.used[key]+count>self.c['collection_native_caps'][key]:raise StageClosed('Native cap:'+key)
        self.used[key]+=count;self.parent.store.event('direct_charge',key=key,count=count);self.persist('RUNNING')

    def reserve(self,**counts):
        self.tick()
        if any(self.used[k]+v>self.c['collection_native_caps'][k] for k,v in counts.items()):raise StageClosed('Native counter cap')
        began=time.perf_counter();self.txid=self.tx.reserve(counts,self.unit_key or 'constructor');self.parent.store.event('transaction_op',operation='reserve',transaction=self.txid,seconds=time.perf_counter()-began)
        for k,v in counts.items():self.used[k]+=v
        self.persist('RUNNING')
        if self.parent.store.crash_after_reserve:
            write(self.parent.run/'READY_AFTER_RESERVE.json',dict(transaction=self.txid,real_native=0))
            while True:time.sleep(.1)

    def commit(self,counts):
        for k,v in counts.items():self.tx.confirm_call(k,v)
        began=time.perf_counter();self.tx.commit(self.txid);self.parent.store.event('transaction_op',operation='commit',transaction=self.txid,seconds=time.perf_counter()-began);self.persist('RUNNING')

    def begin_trial(self,key,length):
        if self.trial_pending is not None:raise RuntimeError('Unresolved trial')
        if not 1<=length<=429:raise ValueError('Qualified primitive path length')
        if self.unit_trial+length>self.c['collection_per_unit_trial_controls']:raise StageClosed('Per-attempt25000trialcontrolcap')
        self.reserve(candidates=1,candidate_restores=1,trial_controls=length,trial_physics=length*50)
        self.unit_trial+=length
        self.trial_pending=dict(key=key,length=length,start=self.completed_physics['trial'])

    def finish_trial(self):
        p=self.trial_pending
        if p is None or self.completed_physics['trial']-p['start']!=p['length']*50:raise ValueError('Trial actual count differs')
        self.commit(dict(candidates=1,candidate_restores=1,trial_controls=p['length'],trial_physics=p['length']*50))
        self.trial_pending=None

    def persist(self,status):
        write(self.path,dict(status=status,contract_digest=self.c['digest'],used=self.used,
            completed_physics=self.completed_physics,pending=self.tx.state['pending'],
            unit_key=self.unit_key,unit_trial=self.unit_trial),replace=True)

    def close(self):
        self.tx.close();self.parent.store.register(self.run/'native_transactions/WRITER.json',self.run/'native_transactions/LEDGER.json')


def joint(state):return bool(state['dxy']<=.015 and state['yaw_error_deg']<=5)


def collect_attempt(world,b,unit,number,path_provider=None):
    from research.privileged_native_cut import geometry
    from spatial.expert import expert_config
    c=b.c;config=expert_config();folder=b.run;stem='unit_'+str(number)
    b.begin_unit(unit['key']);state=world.reset(unit['root'],unit['delta'])
    initial_hash=hashlib.sha256(state['qpos'].tobytes()).hexdigest()
    packet=dict(seed=unit['root'],delta=unit['delta'],integration=world.integration(world.live),model_body_pos=world.model.body_pos.copy())
    b.dump(folder/(stem+'_initial'),dict(packet=packet,state=state,pixels=world.images(),rng=world.rng.bit_generator.state))
    task=TaskHold();task.observe(0,joint(state),initial=True)
    states=[state];actions=[];plans=[];sweeps=0;last_action=None
    while task.outcome=='RUNNING' and len(actions)<c['per_unit_live_cap']:
        if task.first_hit is not None:path=np.asarray([last_action],np.float32)
        else:
            if sweeps>=c['per_unit_sweeps']:
                task.outcome='RESOURCE_CENSORED';break
            b.charge('sweeps');truth=world.record(world.live)
            paths=(geometry.paths if path_provider is None else path_provider)(truth,unit['root']+sweeps*100003,config)
            if len(paths)!=48:raise ValueError('Qualified48candidateidentity')
            chosen=None;trials=[]
            original=world.live.__getstate__();model=world.model.__getstate__();rng=str(world.rng.bit_generator.state)
            for candidate,path in enumerate(paths):
                key=stem+'_sweep_'+str(sweeps)+'_trial_'+str(candidate)
                b.begin_trial(key,len(path));world.copy_live_to_trial()
                records=[world.record(world.trial)]
                for action in path:records.append(world.step(world.trial,action,'trial'))
                if world.live.__getstate__()!=original or world.model.__getstate__()!=model or str(world.rng.bit_generator.state)!=rng:
                    raise ValueError('Trial changed live/model/RNG')
                cost=geometry.score(records[-1],truth['target_xy'],truth['target_yaw'],len(path))
                b.dump(folder/'trials'/key,dict(path=path,records=records,cost=cost,candidate=candidate,sweep=sweeps))
                b.finish_trial();trials.append(dict(stem='trials/'+key,cost=cost,controls=len(path)))
                if chosen is None or cost<chosen['cost']:chosen=dict(path=path.copy(),cost=cost,candidate=candidate)
            name=stem+'_sweep_'+str(sweeps)+'.json'
            write(folder/name,dict(trials=trials,selected=chosen['candidate'],rule='Firststrictminimumoriginalscore'))
            plans.append(name);sweeps+=1;path=chosen['path']
        for action in path:
            if len(actions)>=c['per_unit_live_cap']:break
            state=world.step(world.live,action,'live');pixels=world.images();actions.append(action.copy());states.append(state)
            b.dump(folder/'steps'/(stem+'_'+str(len(actions)).zfill(4)),dict(state=state,action=np.asarray(action,np.float32),pixels=pixels))
            b.commit(dict(live_controls=1,live_physics=50));last_action=action.copy()
            task.observe(len(actions),joint(state))
            if task.outcome!='RUNNING' or task.first_hit is not None:break
        write(folder/'STATUS.json',dict(status='RUNNING',key=unit['key'],controls=len(actions),first_hit=task.first_hit,hold=task.held_controls),replace=True)
    if task.outcome=='RUNNING':task.outcome='TASK_FAIL'
    checks=[];replay_ok=False
    if task.outcome=='FIRST_HIT_AND_HOLD_PASS':
        world.restore_initial_trial(packet)
        for i,(action,expected) in enumerate(zip(actions,states[1:])):
            actual=world.step(world.trial,action,'replay');check=replay_errors(expected,actual)
            b.dump(folder/'steps'/(stem+'_replay_'+str(i+1).zfill(4)),dict(state=actual,action=np.asarray(action,np.float32),checks=check))
            b.commit(dict(replay_controls=1,replay_physics=50))
            if not all(v['passed'] for v in check.values()) or joint(actual)!=joint(expected):raise ValueError('Numeric replay failed')
            checks.append(check)
        replay_ok=True
    row=dict(**unit,outcome=task.outcome,first_hit=task.first_hit,held_controls=task.held_controls,
        controls=len(actions),steps=len(actions),replay_ok=replay_ok,label_qualified=task.outcome=='FIRST_HIT_AND_HOLD_PASS' and replay_ok,
        initial_fingerprint=initial_hash,plans=plans,run=str(folder),stem=stem)
    b.dump(folder/(stem+'_trajectory'),dict(states=states,actions=actions,replay_checks=checks))
    write(folder/(stem+'_receipt.json'),row)
    return row


def collect(c,parent,world_factory=World,path_provider=None):
    folder=parent.run/'collection';rows=parent.s.get('collection_rows',[])
    b=CollectionBudget(folder,c,parent);world=None
    try:
        world=world_factory(c,b)
        for index in range(len(rows),len(c['collection_units'])):
            parent.require_clean_pause();unit=c['collection_units'][index]
            parent.reserve('collect:'+unit['key'])
            row=collect_attempt(world,b,unit,index,path_provider)
            if row['initial_fingerprint'] in {r['initial_fingerprint'] for r in rows}:raise ValueError('Duplicate prospective initial physical state')
            rows.append(row);parent.s['collection_rows']=rows;parent.commit();parent.store.reconcile()
            if c.get('pause_after_unit')==len(rows):write(parent.run/'STOP',dict(scope='CPU fixture clean boundary'))
            if row['outcome']=='RESOURCE_CENSORED':raise StageClosed('Attempt primitive sweep cap')
        b.persist('CAPTURE_COMPLETE');write(folder/'RESULT.json',dict(contract_digest=c['digest'],rows=rows))
        return rows
    finally:
        if world is not None:world.close()
        b.close()
