"""GPU engineering measurement only: synthetic forward/backward, no optimizer step."""
import argparse
import json
import os
import subprocess
import time

from manipulation_lab.storage import ROOT, PROJECT, inside, file_hash, read_json, write_json
from manipulation_lab.runtime import Blocked, RunLock, owner_alive


def memory_sample():
    raw = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.free,memory.total,utilization.gpu',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
    values = [float(part.strip()) for part in raw.stdout.strip().splitlines()[0].split(',')]
    if len(values) != 3:
        raise Blocked('Cannot establish GPU memory telemetry for rendering probe')
    return {'free_mib': values[0], 'total_mib': values[1], 'utilization_percent': values[2]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--run', default='.runtime/resource_probes/cubeplace_memory_20261009')
    args = parser.parse_args()
    if not args.execute:
        print('Synthetic ACT batch=4 plus one dual-camera 128px reset/render; no data, optimizer updates or complete episodes. Pass --execute for engineering measurement.')
        return
    run = inside(args.run)
    if ROOT / '.runtime/resource_probes' not in run.parents:
        raise ValueError('Resource measurement must use an explicit isolated probe identity')
    if (run / 'RESOURCE_MEASUREMENT.json').exists():
        raise Blocked('Existing resource measurement retained; use its bound evidence or a new explicit probe identity')
    for lock in (PROJECT / '.runtime/campaign.lock', ROOT / '.runtime/worker.lock'):
        if lock.exists():
            token = read_json(lock)
            if owner_alive(token):
                raise Blocked('Existing live experiment owns GPU resources; measurement deferred')
            raise Blocked('Unresolved experiment ownership; measurement does not remove locks')
    from manipulation_lab.cubeplace_operation import worker_environment
    os.environ.update(worker_environment())
    from manipulation_lab.learning import TrainSpec, model, seed_all, runtime_identity
    import torch
    with RunLock(run):
        if not torch.cuda.is_available():
            raise Blocked('CUDA measurement unavailable')
        spec_path = ROOT / 'configs/cubeplace_memory_20261009/B_seed886101.json'
        spec = TrainSpec(**read_json(spec_path))
        baseline = [memory_sample() for _ in range(3)]
        seed_all(spec.seed)
        torch.cuda.reset_peak_memory_stats()
        policy = model(spec, 128)
        batch = {'observation.state': torch.zeros((4, 11), device='cuda'),
                 'observation.images.cam_top': torch.zeros((4, 3, 128, 128), device='cuda'),
                 'observation.images.cam_side': torch.zeros((4, 3, 128, 128), device='cuda'),
                 'action': torch.zeros((4, 16, 4), device='cuda'),
                 'action_is_pad': torch.zeros((4, 16), dtype=torch.bool, device='cuda')}
        started = time.monotonic()
        for _ in range(3):
            policy.train()
            loss, _ = policy(batch)
            loss.backward()
            policy.zero_grad(set_to_none=True)
        policy.eval()
        with torch.no_grad():
            policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
        before_renderer = memory_sample()
        from manipulation_lab.env import CubeEnv
        from manipulation_lab.specs import TaskSpec
        frozen = read_json(ROOT / 'configs/cubeplace_memory_20261009/INITIAL_STATES.json')['payload']
        with CubeEnv(TaskSpec(**frozen['task_spec']), render=True) as env:
            obs = env.reset(frozen['CP3'][0]['seed'])
            if obs['observation.images.cam_top'].shape != (128, 128, 3) or obs['observation.images.cam_side'].shape != (128, 128, 3):
                raise Blocked('Renderer probe does not match the registered dual-camera shape')
            renderer_samples = []
            for _ in range(3):
                env.observe()
                renderer_samples.append(memory_sample())
                time.sleep(.25)
        # Adam's two float32 moment buffers are accounted analytically without updating weights.
        moments = sum(p.numel() * p.element_size() * 2 for p in policy.parameters() if p.requires_grad)
        peak = torch.cuda.max_memory_reserved()
        result = {'schema': 'cubeplace-memory-resource-probe-v1', 'synthetic': True, 'optimizer_updates': 0,
                  'scientific_episodes': 0, 'config_sha256': file_hash(spec_path), 'runtime': runtime_identity(),
                  'device': torch.cuda.get_device_name(0), 'peak_reserved_bytes': peak,
                  'adam_moment_bytes_estimate': moments, 'active_seconds': time.monotonic() - started,
                  'baseline_samples': baseline, 'before_renderer': before_renderer,
                  'act_and_renderer_samples': renderer_samples,
                  'renderer_shape': [2, 128, 128, 3], 'optimizer_state_basis': 'analytic two Adam moment tensors',
                  'limitation': 'Short synthetic ACT plus actual reset/render; no optimizer step, full episode or checkpoint I/O; device telemetry includes desktop allocation noise'}
        from manipulation_lab.operator import fingerprint
        from manipulation_lab.storage import digest
        result['project_code_fingerprint_sha256'] = digest(fingerprint())
        result['probe_source_sha256'] = file_hash(__file__)
        write_json(run / 'RESOURCE_MEASUREMENT.json', result)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
