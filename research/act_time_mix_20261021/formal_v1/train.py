"""Formal 250-update arm in an existing owned runtime; no allocation side effects."""
import copy
import json
import os
from pathlib import Path
import time
from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha, digest, atomic
from research.act_time_mix_20261021 import core
from research.act_time_mix_20261021.driver import paired_numpy, batch_hash
from .inputs import ready, asset, PairedSampler


def run(root, contract, directory, arm, publish, *, resume=None, guard=lambda:None,boundary=lambda *args:None):
    """publish(path, label) must return a full-provider-readback receipt.

    A clean PAUSED checkpoint may resume on the identical platform. An interrupted
    attempt remains UNKNOWN and needs explicit reconciliation, never auto-replay.
    """
    c = read(contract); ds, manifest, proof = ready(root, c)
    if arm not in c['arms']:
        raise ValueError('Unknown arm')
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    identity = digest(dict(contract_sha256=sha(contract), arm=arm))
    if resume is None and any(directory.iterdir()):
        raise FileExistsError('Fresh formal arm needs empty directory')
    if resume is not None:
        paused = read(directory/'STATUS.json')
        if paused.get('status') != 'PAUSED' or paused.get('checkpoint') != str(resume):
            raise ValueError('Only exact clean paused checkpoint may resume')
        resume = Path(resume)
        if resume.resolve().parent != directory.resolve():
            raise ValueError('Checkpoint belongs to another arm/run')
        saved_receipt = read(resume.with_suffix('.PROVIDER.json'))
        if saved_receipt['sha256'] != sha(resume) or saved_receipt['bytes'] != resume.stat().st_size:
            raise ValueError('Paused provider-backed capsule changed')
    if (directory/'FINAL.json').exists():
        raise ValueError('Completed arm cannot replay')
    # Exclusive per-attempt ownership. The host additionally owns the endpoint.
    lock = directory/'WRITER.json'
    atomic(lock, dict(pid=os.getpid(), epoch=time.time(), identity=identity))
    import torch
    from research.pusht_act_pool_20261021.portable_unit import state, vendor_act
    step = 0; receipt = None
    counts = dict(current_forward=0, anchor_forward=0, backward=0, optimizer_returned=0, zero_latent_verified=0)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('Formal CUDA required; no local fallback')
        import inspect
        from lerobot.policies.act import modeling_act
        platform = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                        native_source_sha256=sha(inspect.getfile(modeling_act)))
        source = c['initial_model']
        policy = vendor_act.make_model(c['seed'], asset(root, source['config']), asset(root, source['backbone']))
        initial = torch.load(asset(root, source['checkpoint']), map_location='cpu', weights_only=False)
        if initial['step'] != 5000 or initial['identity'] != source['checkpoint_identity']:
            raise ValueError('Formal tensor capsule identity differs')
        policy.load_state_dict(initial['model'], strict=True)
        theta0 = state.fingerprint(initial['model']); del initial
        if theta0 != read(asset(root,source['manifest']))['tensor_fingerprint']:
            raise ValueError('Formal tensor fingerprint differs')
        trainable = core.configure(policy)
        anchor = copy.deepcopy(policy); core.configure(anchor, anchor=True)
        opt, sched = core.optimizer(policy)
        if opt.state:
            raise ValueError('Formal adaptation must start with zero optimizer momentum')
        sampler = PairedSampler(ds.rows, c['seed'])
        fixed = lambda: state.fingerprint({n:v for n,v in policy.state_dict().items() if n not in trainable})
        frozen_before, anchor_before = fixed(), state.fingerprint(anchor.state_dict())
        if resume is not None:
            saved = torch.load(resume, map_location='cpu', weights_only=False)
            if saved['theta0'] != theta0 or saved['anchor_file_sha256'] != source['checkpoint']['sha256']:
                raise ValueError('Immutable anchor changed')
            step = state.restore(saved, policy, opt, sched, sampler, identity, platform)
            counts = saved['counts']; del saved
            if step != sampler.calls or not 0 < step < 250:
                raise ValueError('Invalid formal recovery cursor')
        atomic(directory/('MODEL_'+str(step)+'.json'), dict(theta0=theta0, platform=platform,
               source=source, proof=proof, identity=identity, trainable=trainable))
        event_path = directory/('CALLS_'+str(step)+'.jsonl')
        def event(name):
            counts[name] += 1
            with event_path.open('a') as out:
                out.write(json.dumps(dict(event=name, count=counts[name], step=step, epoch=time.time()))+'\n')
                out.flush(); os.fsync(out.fileno())
        opt.register_step_post_hook(lambda *args:event('optimizer_returned'))
        def zcheck(module, args):
            if torch.count_nonzero(args[0]):
                raise ValueError('Nonzero latent')
            event('zero_latent_verified')
        def forbid(*args):
            raise ValueError('Posterior forbidden')
        for model in (policy, anchor):
            model.model.encoder_latent_input_proj.register_forward_pre_hook(zcheck)
            model.model.vae_encoder.register_forward_pre_hook(forbid)
        while step < 250:
            guard()
            indices = sampler.draw(); x, y = paired_numpy(ds, indices)
            input_proof = dict(indices=indices, current=batch_hash(x), past=batch_hash(y))
            x = {k:torch.from_numpy(v).cuda() for k,v in x.items()}
            y = {k:torch.from_numpy(v).cuda() for k,v in y.items()}
            opt.zero_grad(set_to_none=True)
            event('current_forward'); p = core.zero_latent_forward(policy, x)
            with torch.no_grad():
                event('anchor_forward'); q = core.zero_latent_forward(anchor, y)
            loss, bc, pair = core.losses(p,q,x['action'],x['action_is_pad'],c['arms'][arm])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            event('backward'); loss.backward()
            grads = [p.grad for p in policy.parameters() if p.requires_grad and p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(torch.count_nonzero(g) for g in grads):
                raise ValueError('No nonzero finite gradients')
            if any(p.grad is not None for p in anchor.parameters()) or any(p.grad is not None for p in policy.parameters() if not p.requires_grad):
                raise ValueError('Frozen gradient')
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(),10.,error_if_nonfinite=True)
            opt.step(); sched.step(); torch.cuda.synchronize(); step += 1
            expected = dict(current_forward=step, anchor_forward=step, backward=step, optimizer_returned=step, zero_latent_verified=2*step)
            if counts != expected:
                raise ValueError('Actual counters differ')
            atomic(directory/f'STEP_{step:04}.json', dict(step=step, inputs=input_proof, loss=float(loss.detach()),
                   Lbc=float(bc.detach()), Lpair=float(pair.detach()), gradient_norm=float(norm), counts=dict(counts)))
            stopping = (directory.parent.parent/'STOP').exists()
            if step % 25 == 0 or stopping or step == 250:
                if fixed() != frozen_before or state.fingerprint(anchor.state_dict()) != anchor_before:
                    raise ValueError('Frozen model/anchor drift')
                capsule = state.payload(step,policy,opt,sched,sampler,identity,0.,platform)
                capsule.update(sampled_windows=step*4, counts=dict(counts), theta0=theta0,
                               anchor_file_sha256=source['checkpoint']['sha256'], data_contract_id=manifest['contract_id'])
                path = directory/f'step{step:04}.pt'; state.save(path,capsule)
                receipt = publish(path, f'{arm}-STEP{step:04}')
                if (receipt.get('sha256') != sha(path) or receipt.get('bytes') != path.stat().st_size
                        or receipt.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'):
                    raise ValueError('Full provider readback missing')
                atomic(directory/f'step{step:04}.PROVIDER.json',receipt)
                atomic(directory/'STATUS.json',dict(status='COMPLETE' if step==250 else ('PAUSED' if stopping else 'RUNNING'),
                       checkpoint=str(path), step=step, counts=dict(counts)), replace=True)
                if stopping and step < 250:
                    return dict(status='PAUSED', step=step, checkpoint=str(path))
                if not stopping:
                    boundary('checkpoint',f'{arm}-step{step:04}')
        result = dict(status='ARM_TRAINED_PENDING_PAIRED_EVALUATION', arm=arm, step=step, counts=counts,
                      theta0=theta0, checkpoint=str(path), provider=receipt, identity=identity)
        atomic(directory/'FINAL.json',result)
        return result
    except BaseException as exc:
        atomic(directory/'FAILURE.json',dict(status='FAILED_NO_AUTOMATIC_REPLAY',step=step,counts=counts,error_type=type(exc).__name__))
        raise
    finally:
        # Only remove the exclusive lock owned by this live call, never stale locks.
        if lock.exists() and read(lock).get('pid') == os.getpid():
            lock.unlink()
