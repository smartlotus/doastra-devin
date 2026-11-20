"""Execute exact pinned native serving methods with toy chunks, no neural model."""
import ast
from collections import deque
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile
from .serving import Serving, ARMS, OBS_KEYS


def native_types(wheel):
    import torch
    from torch import Tensor
    data=Path(wheel).read_bytes()
    if hashlib.sha256(data).hexdigest() != 'f701eac90cb37adf47460761883a22f8244f0d1ba12d61ab2d99c42e291d3865':
        raise ValueError('Pinned production wheel differs')
    with zipfile.ZipFile(wheel) as archive:
        source=archive.read('lerobot/policies/act/modeling_act.py')
    module=ast.parse(source)
    ensemble=next(x for x in module.body if isinstance(x,ast.ClassDef) and x.name=='ACTTemporalEnsembler')
    policy=next(x for x in module.body if isinstance(x,ast.ClassDef) and x.name=='ACTPolicy')
    methods=[x for x in policy.body if isinstance(x,ast.FunctionDef) and x.name in ('reset','select_action')]
    cls=ast.ClassDef(name='NativeServingMethods',bases=[],keywords=[],body=methods,decorator_list=[])
    selected=ast.fix_missing_locations(ast.Module(body=[ensemble,cls],type_ignores=[]))
    namespace={'torch':torch,'Tensor':Tensor,'deque':deque}
    exec(compile(selected,'PINNED_WHEEL_NATIVE_METHODS','exec'),namespace)
    return namespace['NativeServingMethods'],namespace['ACTTemporalEnsembler'],hashlib.sha256(source).hexdigest()


def verify(wheel):
    import torch
    native,ensemble,source_sha=native_types(wheel)
    class Toy(native):
        def __init__(self): self.config=SimpleNamespace(chunk_size=16);self.calls=0
        def eval(self): return self
        def predict_action_chunk(self,batch):
            s=int(batch['observation.state'][0,0]);self.calls+=1
            # Includes valid all-zero vectors and nonzero tail sentinels.
            return torch.tensor([[[0.,0.] if (s+j)%4==0 else [float(s*100+j),-float(s*100+j)]
                for j in range(16)]])
    def obs(t):
        return {OBS_KEYS[0]:torch.zeros(1,3,224,224),OBS_KEYS[1]:torch.zeros(1,3,224,224),
                OBS_KEYS[2]:torch.tensor([[float(t),0,0,0,0]])}
    results={}
    for arm in ARMS:
        p=Toy();s=Serving(p,arm,{'kind':'TOY_NATIVE_SERVING_NOT_NEURAL_CHECKPOINT'},
            {'mean':[.1,.2],'std':[.01,.02]},ensemble)
        s.reset('toy',20);rows=[]
        for t in range(20):
            rows.append(s.step(obs(t)))
            if t==1: cut=s.state()
        try: s.step(obs(20));raise AssertionError('Tail executed')
        except StopIteration: pass
        restored=Serving(Toy(),arm,s.identity,s.stats,ensemble);restored.restore(cut,'cpu')
        replay=[restored.step(obs(t)) for t in range(2,20)]
        assert replay==rows[2:]
        s.reset('reset',1);first=s.step(obs(0));assert first['normalized_action']==[0.,0.]
        assert first['query_count']==1 and all(c['s']==0 for c in first['contributions'])
        if arm=='ACT_H6': assert [r['contributions'][0]['j'] for r in rows[:8]]==[0,1,2,3,4,5,0,1]
        if arm=='ACT_H1': assert all(r['contributions'][0]['j']==0 for r in rows)
        if arm=='ACT_TE':
            assert rows[1]['contributions'][0]['weight'] > rows[1]['contributions'][1]['weight']
            assert len(rows[18]['contributions'])==16
        results[arm]=dict(rows=rows,query_count=rows[-1]['query_count'],state_replay_equal=True,reset_equal=True)
    return dict(status='PINNED_NATIVE_SERVING_TOY_PASS',native_source_sha256=source_sha,
        torch=torch.__version__,model_loads=0,optimizer_updates=0,neural_forward=0,
        limitation='Exact native reset/select_action/ensemble executed; toy chunk producer. Not real checkpoint inference.',arms=results)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--wheel',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=verify(a.wheel);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf8') as f: json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='arms'}))
