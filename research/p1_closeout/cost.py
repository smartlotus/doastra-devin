"""One hardware/precision/timing protocol across every deployed model."""
from pathlib import Path
import platform
import time
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from .contract import FTE_RUNS, read
from .evaluation import server_for, close
from .runtime import Budget, progress, bind


def measure(cfg, root_run, run, name, *, device='cuda'):
    import torch
    from spatial.backend import RealBackend
    run = Path(run)
    bind(run, cfg, extra={'model': name, 'cost_protocol': cfg['cost']})
    budget = Budget(run, cfg['caps_hours']['cost_per_model'])
    torch.set_num_threads(4)
    backend = RealBackend(device)
    server = None
    try:
        backend.reset(common.condition_for_cell('home'), 20271001)
        entry = read(FTE_RUNS[0] / 'FTE_SPLIT.json')['train'][0]
        arrays, _ = bridge.load_episode_arrays(cfg['receipt'], entry)
        window = bridge.window_observation(arrays, 0)
        if device.startswith('cuda'): torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        server = server_for(cfg, root_run, name, backend, device)
        server.synchronize()
        load_ms = (time.perf_counter() - started) * 1000
        if hasattr(server, 'model'): modules = {'model': server.model}
        elif hasattr(server, 'head'): modules = {'head': server.head, 'encoder': server.teacher.policy}
        elif hasattr(server, 'server'): modules = {'teacher': server.server.policy}
        else: modules = {}
        params = sum(p.numel() for module in modules.values() for p in module.parameters())
        bytes_ = sum(p.numel()*p.element_size() for module in modules.values() for p in module.parameters())
        timings = []
        for index in range(1 + cfg['cost']['warmup'] + cfg['cost']['repeats']):
            budget.tick(); server.synchronize()
            start = time.perf_counter(); result = server.chunk(window); server.synchronize()
            timings.append((time.perf_counter() - start)*1000)
            if np.asarray(result).shape != (6, 2) or not np.isfinite(result).all():
                raise ValueError('cost protocol output mismatch')
            progress(run, 'cost ' + name, samples_done=index+1,
                     samples_planned=1+cfg['cost']['warmup']+cfg['cost']['repeats'])
        warm = timings[1+cfg['cost']['warmup']:]
        payload = {'status': 'COMPLETE', 'model': name, 'parameters_total': int(params),
            'parameter_bytes': int(bytes_), 'model_load_ms': load_ms, 'cold_first_call_ms': timings[0],
            'warm_ms_p50': float(np.quantile(warm, .5)), 'warm_ms_p95': float(np.quantile(warm, .95)),
            'warm_raw_ms': warm, 'protocol': cfg['cost'], 'device': device, 'torch': torch.__version__,
            'hardware': torch.cuda.get_device_name() if device.startswith('cuda') else platform.processor(),
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved() if device.startswith('cuda') else None,
            'teacher_online': name == 'teacher', 'end_to_end_control_frequency_claim': False,
            'original_teacher_training_cost': cfg['teacher_prior'], 'contract_digest': cfg['digest']}
        budget.tick()
        common.write_json(run / 'RESULT.json', payload)
        return payload
    finally:
        if server is not None: close(server)
        backend.close()
