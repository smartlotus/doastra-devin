"""Controlled routing doubles; explicitly no native or neural qualification."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .native import episode, PartialEpisode


class WorldDouble:
    def __init__(self):
        self.ledger=SimpleNamespace(completed_physics={'live':0},commit=lambda:None)
        self.live=SimpleNamespace(ncon=0)
        self.model=SimpleNamespace(body_pos=np.zeros((2,3)),body_quat=np.zeros((2,4)))
        self.block,self.ee=0,1
        self.calls=[]
    def integration(self,_):return np.zeros(10)
    def record(self):return dict(joint_state=np.zeros(5),integration=np.zeros(10),dxy=.1,yaw_error_deg=10.)
    def reset(self,*args,**kwargs):self.calls.append('reset');return self.record()
    def images(self):
        self.calls.append('images')
        a=np.arange(224*224*3,dtype=np.uint8).reshape(224,224,3)
        return dict(cam_top=a,cam_side=a.copy())
    def step(self,_,action,kind):
        self.calls.append('step');self.ledger.completed_physics[kind]+=50;return self.record()


class ServerDouble:
    def __init__(self,x):self.x=x;self.calls=0;self.resets=0
    def reset(self):self.resets+=1
    def synchronize(self):pass
    def chunk(self,window):
        self.calls+=1
        return np.tile(np.asarray([self.x,0],np.float32),(16,1))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    kw=dict(root=2036305999,delta=[0.,0.],inference_seed=7101,
            bounds=([.075,-.17],[.39,.17]),max_controls=6,qualification=True)
    w,s=WorldDouble(),ServerDouble(.2);v=episode(w,s,**kw)
    assert v['status']=='QUALIFICATION_PREFIX_COMPLETE' and v['controls_completed']==6
    assert s.calls==1 and s.resets==1 and w.calls.count('images')==7
    assert [p['lane'] for p in v['proposals']]==list(range(6))
    w,s=WorldDouble(),ServerDouble(.4);v=episode(w,s,**kw)
    assert v['status']=='VALID_FAILURE' and v['envelope_compliance']==0 and 'step' not in w.calls
    w,s=WorldDouble(),ServerDouble(float('nan'))
    try:episode(w,s,**kw)
    except PartialEpisode as e:assert e.result['status']=='UNKNOWN' and 'step' not in w.calls
    else:raise AssertionError('Nonfinite prediction accepted')
    w,s=WorldDouble(),ServerDouble(.2)
    try:episode(w,s,paired_initial='different',**kw)
    except PartialEpisode as e:assert e.result['status']=='UNKNOWN' and s.calls==0
    else:raise AssertionError('Different paired state accepted')
    source=Path(__file__).with_name('native.py')
    out=dict(status='CPU_ROUTING_DOUBLE_CHECKS_PASS_NOT_NATIVE_QUALIFICATION',
             source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             checks=['H6 lanes and one query','one reset and seven observation calls',
                     'finite illegal refused before step','nonfinite UNKNOWN before step',
                     'paired mismatch refused before inference'],
             actual_native_controls=0,actual_model_loads=0,actual_optimizer_updates=0)
    with Path(a.output).open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
    print(json.dumps(out))

if __name__=='__main__':main()
