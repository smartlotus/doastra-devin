"""Conservative path reservations, actual committed work and bounded recovery."""
from pathlib import Path
import time
from research.skill_recovery import common


class Paused(RuntimeError):pass
class Exhausted(RuntimeError):pass


class Ledger:
    def __init__(self,run,c,clock=time.monotonic,wall=time.time):
        self.run=Path(run);self.path=self.run/'budget_ledger.json';self.c=c
        self.clock=clock;self.wall=wall;self.last=clock()
        keys=[x['key'] for x in c['cases']]
        self.state=common.read_json(self.path) if self.path.exists() else dict(
            contract_digest=c['digest'],caps=c['caps'],spent_seconds=0.,case_seconds={k:0. for k in keys},
            used={n:0 for n in c['caps']},case_used={k:{} for k in keys},active_case=None,
            trial_attempts={},trial_specs={},pending_trial=None,accounted_trials=[],sweeps_reserved=[],actual_trial_controls=0,
            actual_trial_substeps=0,unknown_trial_reserved_controls=0,unknown_trials={},unknown_events=[],session_open=False)
        s=self.state
        if s['contract_digest']!=c['digest'] or s['caps']!=c['caps']:raise ValueError('cumulative budget identity changed')
        if s['session_open']:
            gap=wall()-s['last_accounted_wall']
            if gap<0:raise ValueError('clock moved backward over interrupted worker')
            s['spent_seconds']+=gap
            if s['active_case'] is not None:s['case_seconds'][s['active_case']]+=gap
        s['session_open']=True;self.save()

    def save(self):
        now=self.clock();delta=max(0.,now-self.last);self.last=now
        s=self.state;s['spent_seconds']+=delta
        if s['active_case'] is not None:s['case_seconds'][s['active_case']]+=delta
        s['last_accounted_wall']=self.wall();common.write_json(self.path,s)

    def close(self):self.state['session_open']=False;self.save()

    def activate(self,key):
        self.save()
        if key not in self.state['case_used']:raise ValueError('foreign case')
        self.state['active_case']=key;self.save();self.boundary()

    def boundary(self):
        self.save();s=self.state;key=s['active_case']
        if s['spent_seconds']>=self.c['cap_seconds']:raise Exhausted('global worker time cap')
        if key is not None and s['case_seconds'][key]>=self.c['case_seconds_cap']:raise Exhausted('case worker time cap')
        if (self.run/'STOP').exists() or (common.ROOT/'STOP').exists():
            raise Paused('pause at completed trial or at most six live controls and native checkpoint')

    def reserve(self,amounts):
        s=self.state;key=s['active_case']
        for n,amount in amounts.items():
            if type(amount) is not int or amount<0 or n not in s['caps']:raise ValueError('invalid resource reservation')
            if s['used'][n]+amount>s['caps'][n]:raise Exhausted(n+' global cap')
            cap=self.c['case_caps'][key].get(n)
            if cap is not None and s['case_used'][key].get(n,0)+amount>cap:raise Exhausted(n+' case cap')
        for n,amount in amounts.items():
            s['used'][n]+=amount;s['case_used'][key][n]=s['case_used'][key].get(n,0)+amount
        self.save()

    def reserve_sweep(self,key):
        s=self.state;case=s['active_case']
        if key in s['sweeps_reserved']:return
        if (s['used']['planning_sweeps']>=s['caps']['planning_sweeps']
            or s['case_used'][case].get('planning_sweeps',0)>=self.c['case_caps'][case]['planning_sweeps']):
            raise Exhausted('fixed planning sweep cap')
        s['used']['planning_sweeps']+=1
        s['case_used'][case]['planning_sweeps']=s['case_used'][case].get('planning_sweeps',0)+1
        s['sweeps_reserved'].append(key);self.save()

    def begin_trial(self,key,identity,length,qualification=False):
        if type(length) is not int or not 1<=length<=429 or type(qualification) is not bool:
            raise ValueError('invalid bounded trial reservation')
        self.boundary();self.reconcile_pending();s=self.state
        attempts=s['trial_attempts'].get(key,0)
        if attempts>=2:raise Exhausted('two charged attempts for this fixed trial exhausted')
        old=s['unknown_trials'].get(key)
        if old is not None and old!=identity:raise ValueError('unknown trial cannot change identity/path on retry')
        spec=dict(length=length,qualification=qualification,case_key=s['active_case'])
        if key in s['trial_specs'] and s['trial_specs'][key]!=spec:raise ValueError('fixed trial specification changed')
        amounts=dict(trial_controls=length,trial_substeps=length*50,trial_copies=1)
        amounts['qualification_controls' if qualification else 'candidate_attempts']=length if qualification else 1
        # One atomic ledger transaction binds the reservation and pending trial;
        # a crash cannot reserve work without retaining its immutable identity.
        for n,amount in amounts.items():
            if s['used'][n]+amount>s['caps'][n]:raise Exhausted(n+' global cap')
            cap=self.c['case_caps'][s['active_case']].get(n)
            if cap is not None and s['case_used'][s['active_case']].get(n,0)+amount>cap:raise Exhausted(n+' case cap')
        for n,amount in amounts.items():
            s['used'][n]+=amount;s['case_used'][s['active_case']][n]=s['case_used'][s['active_case']].get(n,0)+amount
        s['trial_attempts'][key]=attempts+1
        s['trial_specs'][key]=spec
        row=dict(identity,attempt=attempts+1,reserved_controls=length,reserved_substeps=length*50,
                 qualification=qualification)
        s['pending_trial']=dict(key=key,row=row);self.save()
        return row

    def reconcile_pending(self):
        s=self.state;p=s['pending_trial']
        if p is None:return
        saved=common.episode_unit(self.run,'trials',p['key'])
        tag=p['key']+'#'+str(p['row']['attempt'])
        if tag in s['accounted_trials']:s['pending_trial']=None;self.save();return
        if saved is None:
            identity={k:v for k,v in p['row'].items() if k not in ('attempt','reserved_controls','reserved_substeps','qualification')}
            s['unknown_trials'][p['key']]=identity
            s['unknown_trial_reserved_controls']+=p['row']['reserved_controls']
            s['unknown_events'].append(dict(tag=tag,reserved_controls=p['row']['reserved_controls'],identity=identity))
        else:
            row,_=saved
            if any(row.get(n)!=v for n,v in p['row'].items()):raise ValueError('committed trial identity differs from pending reservation')
            if not (0<=row['completed_controls']<=row['reserved_controls'] and 0<=row['completed_substeps']<=row['reserved_substeps']):
                raise ValueError('invalid committed actual work counts')
            s['actual_trial_controls']+=row['completed_controls'];s['actual_trial_substeps']+=row['completed_substeps']
        s['accounted_trials'].append(tag);s['pending_trial']=None;self.save()
