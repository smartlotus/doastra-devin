"""Fault injection into real file transactions with native/serving doubles only."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
from .durable import Ledger, run_unit, qualify_prefix
from .verify_native_routing import WorldDouble, ServerDouble

CAPS=dict(evaluation_resets=1,live_controls=6,live_physics=300)


class MeteredDouble(WorldDouble):
    def __init__(self,path,fail=False):
        super().__init__();self.ledger=Ledger(path,CAPS,time.time()+60);self.fail=fail
    def reset(self,*args,**kwargs):
        self.ledger.charge('evaluation_resets');return super().reset(*args,**kwargs)
    def step(self,_,action,kind):
        self.calls.append('step');self.ledger.reserve(live_controls=1,live_physics=50)
        for i in range(50):
            self.ledger.completed_physics['live']+=1;self.ledger.confirm_call('live_physics')
            if self.fail and i==6:raise RuntimeError('Injected failure after7 simulated physics calls')
        self.ledger.confirm_call('live_controls');return self.record()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='pi0_durable_') as temp:
        root=Path(temp);args=dict(root=2036305999,inference_seed=7101,bounds=([.075,-.17],[.39,.17]))
        w=MeteredDouble(root/'good-ledger.json')
        r=qualify_prefix(root/'good',{'fixture':'DOUBLE'},w,ServerDouble(.2),**args)
        assert r['controls_completed']==6 and r['charged_delta']['live_physics']==300 and w.ledger.pending is None
        try:qualify_prefix(root/'good',{'fixture':'DOUBLE'},w,ServerDouble(.2),**args)
        except FileExistsError:pass
        else:raise AssertionError('Completed replay accepted')
        w=MeteredDouble(root/'bad-ledger.json',fail=True)
        try:qualify_prefix(root/'bad',{'fixture':'DOUBLE'},w,ServerDouble(.2),**args)
        except RuntimeError:pass
        else:raise AssertionError('Interrupted prefix accepted')
        saved=json.loads((root/'bad/RESULT.json').read_text())
        assert saved['status']=='UNKNOWN' and saved['physics_completed']==7
        assert saved['pending_native_transaction']['reserved']['live_physics']==50
        assert saved['pending_native_transaction']['confirmed']['live_physics']==7
        assert (root/'bad/CLOSED.json').is_file() and (root/'bad/EVENTS.jsonl').is_file()
        w=MeteredDouble(root/'illegal-ledger.json')
        try:qualify_prefix(root/'illegal',{'fixture':'DOUBLE'},w,ServerDouble(.4),**args)
        except RuntimeError:pass
        else:raise AssertionError('Illegal prefix accepted')
        saved=json.loads((root/'illegal/RESULT.json').read_text())
        assert saved['status']=='QUALIFICATION_FAILED' and saved['controls_completed']==0
        assert w.ledger.used['live_controls']==0
    sources=[Path(__file__).with_name(n) for n in ('durable.py','native.py')]
    v=dict(status='LOCAL_FILE_FAULT_INJECTION_PASS_NOT_NATIVE',
           source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
           checks=['six controls committed','completed output refuses replay','7of50 partial physics preserved UNKNOWN',
                   'journal and closed receipt persisted','finite illegal prefix cannot pass'],
           actual_native_calls=0,actual_neural_queries=0,actual_optimizer_updates=0)
    with Path(a.output).open('x',encoding='utf8') as f:json.dump(v,f,indent=2)
    print(json.dumps(v))

if __name__=='__main__':main()
