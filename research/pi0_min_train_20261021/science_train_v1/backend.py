"""Real model operations, imported but never constructed by local interface tests."""
from .state import REAL,digest


class Pi0Backend:
    execution_kind=REAL
    def __init__(self,model,processor,identity,loading_receipt):
        import torch
        from research.pi0_min_train_20261021.worker import frozen
        if (loading_receipt['pretrained_source_key_count']!=777
                or len(loading_receipt['census'])!=loading_receipt['loaded_state_key_count']
                or not loading_receipt['strict'] or not loading_receipt['all_values_checked']
                or loading_receipt['weight_sha256']!=identity['base_sha256'] or identity['base_sha256']!=
                '8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303'):
            raise ValueError('Strict official Base evidence required')
        if digest(processor.stats)!=identity['stats_sha256']:
            raise ValueError('Processor statistics identity differs')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError('Actual BF16 CUDA required')
        cfg=model.config
        if (cfg.chunk_size,cfg.n_action_steps,cfg.num_inference_steps)!=(16,6,10):
            raise ValueError('Serving/training configuration differs')
        if not cfg.train_expert_only or not cfg.freeze_vision_encoder:raise ValueError('Trainable scope differs')
        cfg.scheduler_warmup_steps=25;cfg.scheduler_decay_steps=250
        self.model,self.processor,self.identity=model,processor,identity
        self.names=[n for n,p in model.named_parameters() if p.requires_grad]
        families=('model.state_proj.','model.action_in_proj.','model.action_out_proj.',
                  'model.action_time_mlp_in.','model.action_time_mlp_out.')
        if (not all(any(n.startswith(k) for n in self.names) for k in families)
            or not any('.gemma_expert.' in n for n in self.names)
            or any(not ('.gemma_expert.' in n or n.startswith(families)) for n in self.names)):
            raise ValueError('Expert/projection census differs')
        self.frozen_hashes=frozen(model)
        self.optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
            lr=1e-6,betas=(.9,.95),eps=1e-8,weight_decay=.01,foreach=False,fused=False)
        self.optimizer.zero_grad(set_to_none=True)

    def update(self,raw,lr,event):
        import torch
        from research.pi0_min_train_20261021.worker import tensor_sha
        self.model.train();batch=self.processor(raw,'cuda')
        for group in self.optimizer.param_groups:group['lr']=lr
        self.optimizer.zero_grad(set_to_none=True)
        event('forward_entered');loss,info=self.model(batch);event('forward_returned')
        if not torch.isfinite(loss):raise ValueError('Nonfinite task loss')
        event('backward_entered');loss.backward();event('backward_returned')
        grads=[p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        if not grads or any(not torch.isfinite(p.grad).all() for p in grads):raise ValueError('Missing/nonfinite gradient')
        norm=torch.nn.utils.clip_grad_norm_(grads,1.)
        if not torch.isfinite(norm) or norm<=0:raise ValueError('Zero/nonfinite norm')
        event('optimizer_entered');self.optimizer.step();event('optimizer_returned')
        self.optimizer.zero_grad(set_to_none=True)
        if any(not torch.isfinite(p).all() for p in self.model.parameters() if p.requires_grad):
            raise ValueError('Nonfinite updated parameter')
        return dict(loss=float(loss.detach()),grad_norm=float(norm),
                    input_hash={k:tensor_sha(v) for k,v in batch.items()},
                    valid_action_vectors=info['valid_action_vectors'])

    def snapshot(self):
        from research.pi0_min_train_20261021.worker import frozen,parameters,rng
        if frozen(self.model)!=self.frozen_hashes:raise ValueError('Frozen parameter/buffer drift')
        if any(p.grad is not None for p in self.model.parameters()):raise ValueError('Uncleared gradients at checkpoint')
        return dict(parameters=parameters(self.model),parameter_order=self.names,
                    optimizer=self.optimizer.state_dict(),rng=rng(),frozen_hashes=self.frozen_hashes,
                    precision='native_bfloat16_with_selected_float32',scaler=None)

    def restore(self,saved):
        import torch
        from research.pi0_min_train_20261021.worker import restore_rng
        if (saved['parameter_order']!=self.names or set(saved['parameters'])!=set(self.names)
            or saved['frozen_hashes']!=self.frozen_hashes or saved['scaler'] is not None
            or saved['precision']!='native_bfloat16_with_selected_float32'):
            raise ValueError('Restore precision/frozen/parameter identity differs')
        target=dict(self.model.named_parameters())
        for n,value in saved['parameters'].items():
            if value.shape!=target[n].shape or value.dtype!=target[n].dtype:raise ValueError('Parameter ABI differs')
        with torch.no_grad():
            for n,value in saved['parameters'].items():target[n].copy_(value.to(target[n].device))
        self.optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng'])
        self.optimizer.zero_grad(set_to_none=True)
