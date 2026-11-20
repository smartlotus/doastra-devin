"""Exercise the new 36-unit orchestration on synthetic states; no simulator/GPU."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import json
from .formal_prepare import prepare
from .formal_evaluate import evaluate
from .formal_audit import audit
from .verify_native import native_types


def main():
    import numpy as np
    import torch
    root=Path(__file__).resolve().parents[2]
    relative=Path('doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/environment_payload/lerobot-0.4.4-1doastra565be0384b32-py3-none-any.whl')
    wheel=root/'webhelp/old'/relative
    if not wheel.is_file():wheel=root/'webhelp'/relative
    native,ensemble,_=native_types(wheel)
    class Toy(native):
        def __init__(self):self.config=SimpleNamespace(chunk_size=16)
        def eval(self):return self
        def state_dict(self):return {}
        def predict_action_chunk(self,batch):return torch.zeros(1,16,2)
    class FakeNative:
        def __init__(self,event):self.event=event
        def reset(self,seed,condition):
            self.seed=seed;self.t=0;self.event('reset_entered',{});self.event('reset_returned',{})
            pixels=np.arange(224*224*3,dtype=np.uint8).reshape(224,224,3)
            self.obs=dict(cam_top=pixels,cam_side=pixels,Rotation=0.,Pitch=0.,Elbow=0.,Wrist_Pitch=0.,Wrist_Roll=0.)
            return self.obs
        def snapshot(self):
            return dict(integration=[self.seed,self.t],target_xy=[0.,0.],target_yaw=0.,current_step=self.t,
                        dxy=0. if self.seed==2036307000 or self.t else .1,yaw_error_deg=0.)
        def step(self,action):
            self.event('control_entered',dict(action=action.tolist()))
            for _ in range(50):self.event('physics_reserved',{});self.event('physics_returned',{})
            self.event('control_returned',dict(action=action.tolist()));self.t+=1
            return self.obs,0.,True,False,{}
        def close(self):pass
    with tempfile.TemporaryDirectory(dir=root/'reports/act_time_20261021',prefix='local_formal_test_') as tmp:
        tmp=Path(tmp);c=prepare(root,tmp/'contract.json');opened=[];published=[];boundaries=[]
        def before_unit(unit):
            from .formal_ledger import Ledger
            assert Ledger(tmp/'run',c).state(unit['id'])=='NOT_RUN'
            boundaries.append(unit['id'])
        def publish_open(path,unit):opened.append(unit['id'])
        def publish_unit(path,unit):
            assert unit['id'] in opened;published.append(unit['id'])
            return dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='SYNTHETIC_NO_NETWORK')
        stats=dict(images=dict(mean=[0.,0.,0.],std=[1.,1.,1.]),state=dict(mean=[0.]*5,std=[1.]*5),action=dict(mean=[0.,0.],std=[1.,1.]))
        result=evaluate(c,tmp/'run',Toy(),stats,{'synthetic':True},FakeNative,publish_unit,publish_open,
                        device='cpu',ensemble_class=ensemble,before_unit=before_unit)
        checked=audit(tmp/'run',c)
        assert result['counts']==dict(SUCCESS=30,FAILURE=0,INVALID_INITIAL=6,UNKNOWN_OPEN_NO_REPLAY=0,NOT_RUN=0)
        assert checked['scientific_complete'] and checked['denominator']==36 and checked['independent_sample_size']==6
        assert sum(r['common_valid_pair'] for r in checked['common_pairmask'])==10
        assert len(opened)==len(published)==36
        assert boundaries==opened
        # Resuming a completed ledger calls neither model inference nor native factory.
        def deny(*args):raise AssertionError('Completed unit replayed')
        again=evaluate(c,tmp/'run',Toy(),stats,{'synthetic':True},deny,deny,deny,device='cpu')
        assert again==result
        from .formal_ledger import Ledger
        def access_failure(unit):raise ValueError('SYNTHETIC_ACCESS_FAILURE')
        try:
            evaluate(c,tmp/'access_failure',Toy(),stats,{'synthetic':True},deny,deny,deny,
                     device='cpu',before_unit=access_failure)
        except ValueError as exc:assert str(exc)=='SYNTHETIC_ACCESS_FAILURE'
        else:raise AssertionError('Access failure was ignored')
        assert Ledger(tmp/'access_failure',c).summary()['counts']['NOT_RUN']==36
        print(json.dumps(dict(status='SYNTHETIC_FORMAL_ORCHESTRATION_PASS',episodes=36,invalid_kept=6,
                              common_pairs=10,boundary_before_OPEN=True,access_failure_opened=0,
                              native_calls=0,neural_models=0,network=0,VM=0)))


if __name__=='__main__':main()
