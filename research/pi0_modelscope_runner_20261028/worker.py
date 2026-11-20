"""Actual HIP Pi0 worker; imported libraries only after Linux/source admission."""
import os
from pathlib import Path
import random
import sys
import time
from state import read, write, sha, space, boundary, commit, checked
from runner import validate_binding


def compare(a, b, torch, np, path='state'):
    exact = any(part in path for part in ('.rng', '.data_state', '.counts', '.schedule'))
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError('Tensor ABI mismatch '+path)
        # torch.load(map_location='cpu') meets live optimizer moments on HIP.
        # Compare detached CPU copies; never mutate optimizer/device state.
        left, right = a.detach().cpu(), b.detach().cpu()
        if a.is_floating_point() and not exact:
            dtype = torch.float64 if a.dtype == torch.float64 or b.dtype == torch.float64 else torch.float32
            left, right = left.to(dtype=dtype), right.to(dtype=dtype)
            ok = torch.isfinite(left).all() and torch.isfinite(right).all() and torch.allclose(left, right, rtol=1e-5, atol=1e-6)
        else:
            ok = torch.equal(left, right)
        if not ok: raise ValueError('Tensor replay mismatch '+path)
    elif isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or a.dtype != b.dtype or not np.array_equal(a,b):
            raise ValueError('Numpy RNG mismatch '+path)
    elif isinstance(a, dict):
        if not isinstance(b, dict) or a.keys()!=b.keys(): raise ValueError('Keys mismatch '+path)
        for k in a: compare(a[k], b[k], torch, np, path+'.'+str(k))
    elif isinstance(a, (list, tuple)):
        if type(a)!=type(b) or len(a)!=len(b): raise ValueError('Sequence mismatch '+path)
        for i,(x,y) in enumerate(zip(a,b)): compare(x,y,torch,np,path+'.'+str(i))
    elif isinstance(a, float):
        import math
        if not math.isfinite(a) or not math.isfinite(b) or (a != b if exact else not math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-6)):
            raise ValueError('Numeric replay mismatch '+path)
    elif a != b:
        raise ValueError('Exact replay mismatch '+path)


def run(root, phase):
    if sys.platform != 'linux': raise RuntimeError('Linux only before torch import')
    root = Path(root); b = read(root/'BINDING.json'); validate_binding(b)
    if phase not in ('reference','replay'): raise ValueError('Unknown phase')
    write(root/(phase+'.STARTED.json'), dict(pid=os.getpid(), epoch=time.time()))
    deadline = read(root/'OPENED.json')['deadline_epoch']
    if time.time() >= deadline or (root/'STOP').exists(): raise RuntimeError('Stopped before model initialization')
    import subprocess
    freeze = subprocess.run([sys.executable,'-m','pip','freeze','--all'], capture_output=True, timeout=60, check=True)
    if freeze.stdout.strip() != (Path(b['environment'])/'pip_freeze.stdout').read_bytes().strip():
        raise ValueError('Installed environment changed since HIP preflight; rerun preflight in this interpreter')
    import torch
    import numpy as np
    torch.set_num_threads(2)
    if not torch.version.hip or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Real Linux HIP native BF16 required, no fallback')
    previous = read(Path(b['environment'])/'tensor_result.json')
    props = torch.cuda.get_device_properties(0)
    if (torch.__version__, torch.version.hip, props.name, getattr(props,'gcnArchName',None)) != (
            previous['torch'], previous['hip'], previous['name'], previous['architecture']):
        raise ValueError('Actual HIP runtime differs from qualification')
    torch.cuda.reset_peak_memory_stats()
    telemetry_start = time.monotonic()
    def telemetry(stage, **extra):
        import json
        import resource
        import shutil
        fields = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':',1)
            if key in ('MemTotal','MemAvailable'):
                fields[key+'_bytes'] = int(value.split()[0])*1024
        free, total = torch.cuda.mem_get_info()
        record = dict(stage=stage, epoch=time.time(), elapsed_seconds=time.monotonic()-telemetry_start,
              host=fields, gpu_free_bytes=free, gpu_total_bytes=total,
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
              peak_reserved_bytes=torch.cuda.max_memory_reserved(),
              process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              disk_free_bytes=shutil.disk_usage(root).free, torch_threads=torch.get_num_threads(), **extra)
        with (root/(phase+'.TELEMETRY.jsonl')).open('a') as f:
            f.write(json.dumps(record)+'\n'); f.flush(); os.fsync(f.fileno())
    telemetry('before_model', capacity_threshold='NOT_ESTABLISHED_FOR_PI0_ON_THIS_HIP_DEVICE')
    # CPU/GPU deterministic APIs are backend-neutral; unsupported HIP ops fail.
    # No CUBLAS flag, NVIDIA spoof or disabling deterministic errors.
    torch.use_deterministic_algorithms(True)
    from research.pi0_min_train_20261021.core import verify_environment, Processor, load_tokenizer, make_config, policy_class, strict_load
    from research.pi0_min_train_20261021.science_next.data import CommonData
    from research.pi0_min_train_20261021.science_train_v1.backend import Pi0Backend
    from research.pi0_min_train_20261021.science_train_v1.state import digest, validate, learning_rate, REAL
    assets = Path(b['assets']); verify_environment(assets)
    if read(Path(b['data'])/'manifest.json').get('synthetic'):
        raise ValueError('Synthetic data cannot qualify actual Pi0')
    data = CommonData(b['data'], b['data_manifest_sha256'], seed=7101)
    if digest(data.stats)!=b['stats_sha256']: raise ValueError('Common statistics differ')
    identity = dict(binding_sha256=sha(root/'BINDING.json'), base_sha256=b['base_sha256'],
                    data_manifest_sha256=b['data_manifest_sha256'], stats_sha256=b['stats_sha256'])
    def seed():
        random.seed(7101); np.random.seed(7101); torch.manual_seed(7101); torch.cuda.manual_seed_all(7101)
    seed()
    proc = Processor(data.stats, load_tokenizer(assets/'tokenizer', read(assets/'TOKENIZER_FILES.json')))
    cfg = make_config(assets/'base/config.json', 'cpu'); cfg.scheduler_warmup_steps=25; cfg.scheduler_decay_steps=250
    model = policy_class()(cfg)
    loading = strict_load(model, assets/'base/model.safetensors', b['base_sha256'])
    write(root/(phase+'.LOADING.json'), loading)
    model.to('cuda'); model.config.device='cuda'
    backend = Pi0Backend(model, proc, identity, loading)
    telemetry('model_initialized')
    seed()
    step=0; metrics=[]
    load = lambda path: torch.load(path, map_location='cpu', weights_only=False)
    def event(name):
        import json
        with (root/(phase+'.CALLS.jsonl')).open('a') as f:
            f.write(json.dumps(dict(event=name, next_update=step+1, completed_updates=step, epoch=time.time()))+'\n')
            f.flush(); os.fsync(f.fileno())
    def payload(): return boundary(step, identity, backend, data, metrics, learning_rate)
    def validate_payload(saved):
        validate(saved, identity, REAL)
        if not saved.get('qualification_only'): raise ValueError('Qualification marker missing')
        return saved
    def save(label):
        space(root, 3*1024**3)
        return commit(root/(label+'.pt'), payload(), torch.save, load, validate_payload)
    def update():
        nonlocal step
        torch.cuda.synchronize(); update_started=time.monotonic()
        event('update_reserved')
        raw, sample = data.next_raw()
        info = backend.update(raw, learning_rate(step+1), event)
        step+=1
        metrics.append(dict(update=step, sample=sample, lr=learning_rate(step), **info))
        event('optimizer_boundary')
        torch.cuda.synchronize()
        telemetry('optimizer_boundary', completed_updates=step, update_elapsed_seconds=time.monotonic()-update_started)
    def stop():
        if (root/'STOP').exists() or time.time() >= deadline-120:
            save(phase+'_pause_'+str(step))
            write(root/(phase+'.PAUSED.json'), dict(step=step, reason='STOP_OR_SAVE_RESERVE', automatic_resume=False))
            return True
        return False
    if phase=='reference':
        if stop(): return 2
        update(); save('step1')
        if stop(): return 2
        update(); save('reference_step2')
        write(root/'REFERENCE_COMPLETE.json', dict(completed_updates=2))
        return 0
    saved = validate_payload(checked(root/'step1.pt',load))
    if saved['step']!=1: raise ValueError('Fresh replay requires exact step1')
    backend.restore(saved['backend']); data.restore(saved['data_state'])
    step=saved['step']; metrics=saved['metrics']
    # Readback before any replay: complete model/optimizer/RNG/sampler state.
    compare(saved, payload(), torch, np)
    del saved
    if stop(): return 2
    update()
    reference = validate_payload(checked(root/'reference_step2.pt',load))
    if reference['step']!=2: raise ValueError('Reference must be step2')
    compare(reference, payload(), torch, np)
    del reference
    write(root/'FRESH_PROCESS_REPLAY.json', dict(status='PASS_THIS_HIP_STATE_ONLY', update=2, rtol=1e-5, atol=1e-6,
          compared='parameters optimizer scheduler RNG sampler counts metrics frozen hashes', cross_hardware_determinism='NOT_ESTABLISHED'))
    while step < b['updates']:
        if stop(): return 2
        update()
    final=save('qualification_final')
    write(root/'QUALIFIED.json', dict(status='ACTUAL_HIP_PI0_QUALIFICATION_ONLY', lineage_updates=step,
          actual_optimizer_returns=step+1, replay_extra_updates=1, formal_updates=0, formal_episodes=0,
          checkpoint=final, independent_final_model_reload='NOT_RUN; step1 fresh-process reload and step2 replay passed'))
    return 0


if __name__ == '__main__':
    root, phase = sys.argv[1:]
    try:
        sys.exit(run(root, phase))
    except Exception as error:
        path = Path(root)/(phase+'.FAILED.json')
        if not path.exists():
            write(path, dict(status='FAILED_PRESERVE_NO_AUTOMATIC_REPLAY', error_type=type(error).__name__,
                             message=str(error), counters='Inspect durable CALLS and checkpoint receipts; in-flight unknown'))
        raise
