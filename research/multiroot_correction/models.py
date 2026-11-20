"""The existing frozen conditioning/head interface with explicit endpoint steps."""
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.matched_terminal.training import optimizer_steps
from research.student636_points_run import make_encoder,release_encoder
from research.rotation_reference.runner import query_data,arrays_digest
from research.teacher_state_effect.branch import integration

def endpoint(folder,expected_sha,expected_steps):
    saved,pointer=base.load_checkpoint(folder)
    if pointer['sha256']!=expected_sha or optimizer_steps(saved['optimizer'])!=expected_steps:
        raise ValueError('exact checkpoint/AdamW endpoint required')
    if saved['step']!=200:raise ValueError('fixed source/final200-update endpoint required')
    return saved,pointer

class FixedStudent:
    def __init__(self,c,folder,expected_sha,expected_steps,ledger):
        import torch
        self.torch=torch;self.encoder=None
        saved,_=endpoint(folder,expected_sha,expected_steps)
        if not torch.cuda.is_available() or 'RTX 5060' not in torch.cuda.get_device_name(0):raise ValueError('required CUDA:0 absent')
        cfg=c['historical_training'];self.stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
        self.head=bridge.build_head(266,{'head':cfg['head']}).to('cuda:0');self.head.load_state_dict(saved['head']);self.head.eval()
        for p in self.head.parameters():p.requires_grad_(False)
        ledger.reserve(backends=1,encoder_loads=1)
        try:self.encoder=make_encoder(ledger.run)
        except BaseException:
            self.close();raise
    def predict(self,history):
        z=np.asarray(self.encoder.conditioning(history),dtype=np.float32)
        if z.shape!=(266,) or not np.isfinite(z).all():raise ValueError('finite frozen266 conditioning required')
        with self.torch.inference_mode():value=self.head(self.torch.as_tensor(z,device='cuda:0')[None])[0].cpu().numpy()
        result=self.stats.unnormalize(value).astype(np.float32)
        if result.shape!=(6,2) or not np.isfinite(result).all():raise ValueError('finite physical H6 required')
        return result
    def close(self):
        release_encoder(self.encoder);self.encoder=None
        if hasattr(self,'head'):del self.head

def prediction(c,ledger,backend,history,key,endpoint_sha,get_student):
    raw=query_data(history);native=integration(backend)
    if (any(raw[n].shape!=(2,224,224,3) or raw[n].dtype!=np.uint8 for n in ('cam_top','cam_side'))
        or raw['joint_state'].shape!=(2,5) or raw['joint_state'].dtype!=np.float32):raise ValueError('canonical source input required')
    identity=dict(contract_digest=c['digest'],endpoint_sha256=endpoint_sha,step=int(backend.env.current_step),
        input_sha256=arrays_digest(raw),native_sha256=arrays_digest(dict(integration=native)))
    unit=common.episode_unit(ledger.run,'queries',key)
    if unit is None:
        student=get_student();ledger.begin_forward('queries',key,'student_calls',identity)
        value=np.asarray(student.predict(history))
        if value.shape!=(6,2) or value.dtype!=np.float32 or not np.isfinite(value).all():raise ValueError('actual finite float32 H6 required')
        if not np.array_equal(integration(backend),native):raise ValueError('inference changed live native state')
        common.episode_unit(ledger.run,'queries',key,row=identity,arrays=dict(raw,prediction=value.copy(),pre_integration=native))
        ledger.finish_forward();unit=common.episode_unit(ledger.run,'queries',key)
    row,a=unit
    if (any(row.get(k)!=v for k,v in identity.items()) or any(not np.array_equal(a[k],v) for k,v in raw.items())
        or not np.array_equal(a['pre_integration'],native) or a['prediction'].shape!=(6,2)
        or a['prediction'].dtype!=np.float32 or not np.isfinite(a['prediction']).all()):
        raise ValueError('cached prediction identity/input changed')
    return a['prediction'].copy()
