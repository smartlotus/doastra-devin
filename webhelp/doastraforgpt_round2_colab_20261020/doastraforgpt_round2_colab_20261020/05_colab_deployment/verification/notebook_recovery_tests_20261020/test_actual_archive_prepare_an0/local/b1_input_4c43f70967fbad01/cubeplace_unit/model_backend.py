"""CubePlace's original ACT recipe, separately scoped from the PushT worker."""
from dataclasses import dataclass
from types import SimpleNamespace
from .adapter import RECIPE,metadata
from . import vendor_model


def admit_cuda(properties):
    """Capability fixture only. Actual cloud construction still requires a real CUDA check."""
    if properties.get("available") is not True or properties.get("device_count",0)<1:
        raise RuntimeError("CUDA unavailable; no CPU fallback for formal training")
    if properties.get("free_bytes",0)<1024**3:
        raise RuntimeError("Insufficient free VRAM")
    # GPU name is evidence, never an admission substring requirement.
    return dict(status="CAPABILITY_CHECK_ONLY",name=properties.get("name"),gpu_executed=False)


def construct(manifest,seed,qualification=False):
    metadata(manifest,formal=not qualification)
    import torch
    if qualification and seed!=886102:
        raise ValueError("Qualification seed is fixed separately from formal seeds")
    if not qualification and seed not in manifest["experiment"]["seeds"]:
        raise ValueError("Unregistered optimizer seed")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    free,_=torch.cuda.mem_get_info()
    admit_cuda(dict(available=True,device_count=torch.cuda.device_count(),
                    free_bytes=free,name=torch.cuda.get_device_name(0)))
    vendor_model.seed_all(seed)
    spec=SimpleNamespace(**{k:RECIPE[k] for k in ("chunk_size","action_steps","dim_model","encoder_layers",
                                                "task_reference","control_memory","pretrained_backbone_weights")},
                         device="cuda")
    policy=vendor_model.model(spec,128).float()
    optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-4,weight_decay=1e-4)
    return policy,optimizer


class SamplingStream:
    def __init__(self,dataset,seed):
        import numpy as np
        self.dataset=dataset
        self.rng=np.random.default_rng(seed+1)
        self.trace=[]
        self.exposure={row["id"]:0 for row in dataset.rows}

    def draw(self):
        indices,trace=self.dataset.sample(self.rng,4,return_trace=True)
        for sample in trace:self.exposure[sample["episode_id"]]+=1
        self.trace.append(dict(update=len(self.trace)+1,samples=trace))
        return indices

    def state(self):
        from copy import deepcopy
        return deepcopy(dict(rng=self.rng.bit_generator.state,sample_trace=self.trace,exposure=self.exposure))

    def restore(self,s):
        from copy import deepcopy
        if set(s["exposure"])!=set(self.exposure) or sum(s["exposure"].values())!=len(s["sample_trace"])*4:
            raise ValueError("Sampling exposure/cursor differs")
        if [r["update"] for r in s["sample_trace"]]!=list(range(1,len(s["sample_trace"])+1)):
            raise ValueError("Sample trace is not contiguous")
        self.rng.bit_generator.state=deepcopy(s["rng"])
        self.trace=deepcopy(s["sample_trace"]);self.exposure=deepcopy(s["exposure"])


def update(policy,opt,dataset,stream):
    import torch,time
    start=time.monotonic();policy.train();opt.zero_grad(set_to_none=True)
    indices=stream.draw()
    batch=dataset.batch(indices,"cuda")
    loss,_=policy(batch)
    if not torch.isfinite(loss):raise FloatingPointError("Nonfinite CubePlace ACT loss")
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),10.,error_if_nonfinite=True)
    opt.step()
    return dict(loss=float(loss.detach()),gradient_norm=float(norm),
                elapsed_s=time.monotonic()-start,sampled_windows=4)


def capsule(step,policy,opt,stream,identity,elapsed,platform,stats):
    if len(stream.trace)!=step:raise ValueError("Incomplete sample trace")
    return dict(step=step,model=policy.state_dict(),optimizer=opt.state_dict(),
                sampler=stream.state(),rng=vendor_model.rng_state(),stats=stats,
                identity=identity,elapsed=elapsed,platform=platform,sampled_windows=step*4,
                recipe=RECIPE,scheduler=None,scaler=None,precision="fp32")

