"""G05 structure probe: measure the compact student *before* any training.

The admission question is answered from measurement, not from arithmetic: a
randomly initialised CompactACT-2F is instantiated and its parameter count,
weight bytes, batch=1 full-chunk latency and inference peak VRAM are measured on
the real device. If any of them exceeds the protocol budget the architecture
version changes - at this point no closed-loop result exists, so that is
pre-registered architecture selection, not tuning after seeing an outcome.

The CPU path is exercised by the test suite; the GPU path is what the admission
report records.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# the documented interface runs this file by path; a script launch puts only its
# own directory on sys.path, so bootstrap the repository root here
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

BACKBONE_RELATIVE = '.runtime/cache/torch/hub/checkpoints/resnet18-f37072fd.pth'


def backbone_path(root=ROOT):
    path = Path(root) / BACKBONE_RELATIVE
    if not path.is_file():
        raise ValueError(f'verified local ResNet18 cache missing at {path}; the '
                         'registered initialization needs it and no download is allowed')
    return path


def local_backbone_cache(root=ROOT):
    """Point torchvision at the project's verified weight cache, read-only.

    ``resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`` resolves through
    ``torch.hub``; the project keeps its verified copy under
    ``.runtime/cache/torch``, so the hub directory is redirected for this
    process and the ImageNet initialization is reproducible offline.
    """
    import torch
    directory = str(Path(root) / '.runtime/cache/torch/hub/checkpoints')
    torch.hub.get_dir = lambda: directory
    return directory


def verify_backbone_pin(spec, root=ROOT):
    """Re-hash the pinned ImageNet cache file before it is used."""
    import hashlib
    pin = spec['backbone_weights']
    path = Path(root) / pin['cache'] / pin['file']
    if not path.is_file():
        raise RuntimeError(f'verified backbone cache missing at {path}')
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    if digest.hexdigest() != pin['sha256']:
        raise RuntimeError(f'backbone weight drift at {path}')
    return path


def quantiles(values):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError('no measurements to summarize')
    def pick(fraction):
        index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
        return ordered[index]
    return {'count': len(ordered), 'min': ordered[0], 'p50': pick(0.50),
            'p95': pick(0.95), 'max': ordered[-1],
            'mean': sum(ordered) / len(ordered)}


def measure_size(model):
    """Parameter count and the bytes a deployment would ship."""
    import torch
    total = 0
    buffers = 0
    for parameter in model.parameters():
        total += parameter.numel() * parameter.element_size()
    for _name, buffer in model.state_dict().items():
        buffers += buffer.numel() * buffer.element_size()
    parameters = model.parameter_count()
    del torch
    return {'parameter_count': int(parameters), 'weight_bytes': int(total),
            'total_tensor_bytes': int(buffers)}


def synthetic_batch(protocol, contract, batch_size, device, seed=0):
    """A deterministic probe batch shaped exactly like a real training batch."""
    import torch
    spec = protocol['student']
    generator = torch.Generator().manual_seed(seed)
    cameras = {}
    for camera in ('cam_top', 'cam_side'):
        raw = torch.zeros((batch_size, 2, 3, 224, 224))
        raw.uniform_(0.0, 1.0, generator=generator)
        cameras[camera] = contract.normalize_images(camera, raw).to(device)
    state = torch.zeros((batch_size, 5))
    state.uniform_(-1.0, 1.0, generator=generator)
    return {'images': cameras,
            'state': contract.normalize_state(state).to(device)}


def measure_latency(model, protocol, contract, *, device='cuda', rounds=None,
                    warmups=None, measurements=None, seed=0):
    """One real full-chunk forward per measurement, CUDA synchronised both sides."""
    import torch
    spec = protocol['student']
    rounds = spec['latency_rounds'] if rounds is None else rounds
    warmups = spec['latency_warmups'] if warmups is None else warmups
    measurements = spec['latency_measurements'] if measurements is None else measurements
    if spec['batch_size'] != 1:
        raise ValueError('the registered latency measurement is batch=1')
    batch = synthetic_batch(protocol, contract, 1, device, seed=seed)
    model.eval()
    samples, per_round = [], []
    for round_index in range(rounds):
        with torch.inference_mode():
            for _ in range(warmups):
                model.forward(batch)
            if torch.cuda.is_available() and str(device).startswith('cuda'):
                torch.cuda.synchronize()
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                for _ in range(measurements):
                    model.forward(batch)
                end_event.record()
                torch.cuda.synchronize()
                per_round.append(start_event.elapsed_time(end_event) / measurements)
                for _ in range(measurements):
                    begin = time.perf_counter()
                    model.forward(batch)
                    torch.cuda.synchronize()
                    samples.append((time.perf_counter() - begin) * 1000.0)
            else:
                for _ in range(measurements):
                    begin = time.perf_counter()
                    model.forward(batch)
                    samples.append((time.perf_counter() - begin) * 1000.0)
                per_round.append(sum(samples[-measurements:]) / measurements)
    summary = quantiles(samples)
    summary['per_round_mean_ms'] = [round(value, 4) for value in per_round]
    summary['clock'] = 'perf_counter' if not (torch.cuda.is_available()
                                             and str(device).startswith('cuda')) \
        else 'cuda_event_and_perf_counter'
    return summary


def measure_peak_vram(model, protocol, contract, *, device='cuda', seed=0):
    import torch
    if not (torch.cuda.is_available() and str(device).startswith('cuda')):
        return {'peak_allocated_bytes': None, 'peak_reserved_bytes': None,
                'device': 'cpu'}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    batch = synthetic_batch(protocol, contract, 1, device, seed=seed)
    model.eval()
    with torch.inference_mode():
        for _ in range(5):
            model.forward(batch)
    torch.cuda.synchronize()
    return {'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
            'peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
            'device': str(device)}


def budget_verdict(protocol, size, latency, vram):
    spec = protocol['student']
    checks = {
        'parameter_count_within_budget':
            size['parameter_count'] <= spec['parameter_count_max'],
        'weights_bytes_within_budget':
            size['weight_bytes'] <= spec['weights_bytes_max'],
        'latency_p95_within_budget':
            (latency['p95'] if latency else math.inf) <= spec['latency_p95_ms_max'],
        'peak_vram_within_budget':
            (vram['peak_allocated_bytes'] if vram.get('peak_allocated_bytes') is not None
             else 0) <= spec['peak_vram_bytes_max'],
    }
    return {'checks': checks, 'passed': all(checks.values()),
            'budgets': {'parameter_count_max': spec['parameter_count_max'],
                        'weights_bytes_max': spec['weights_bytes_max'],
                        'latency_p95_ms_max': spec['latency_p95_ms_max'],
                        'peak_vram_bytes_max': spec['peak_vram_bytes_max']}}


def probe(protocol, contract, *, device='cuda', root=ROOT, rounds=None, warmups=None,
          measurements=None):
    import torch
    from research.deployment_efficiency import g05_student as student_mod
    from research.deployment_efficiency import g05_protocol as protocol_mod
    torch.manual_seed(0)
    cache = local_backbone_cache(root)
    verify_backbone_pin(protocol['student'], root=root)
    model = student_mod.build_student(protocol['student'], contract, device=device)
    model.eval()
    size = measure_size(model)
    latency = measure_latency(model, protocol, contract, device=device, rounds=rounds,
                              warmups=warmups, measurements=measurements)
    vram = measure_peak_vram(model, protocol, contract, device=device)
    verdict = budget_verdict(protocol, size, latency, vram)
    if device == 'cuda' and torch.cuda.is_available():
        vram['device_name'] = torch.cuda.get_device_name(0)
        vram['device_total_bytes'] = int(torch.cuda.get_device_properties(0).total_memory)
        vram['cuda_version'] = torch.version.cuda
    report = {
        'schema': 'g05-structure-probe-v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': protocol['protocol_id'],
        'protocol_digest': protocol_mod.protocol_digest(protocol),
        'device': device,
        'torch_version': torch.__version__,
        'architecture': protocol['student']['architecture'],
        'student_spec': {key: protocol['student'][key] for key in
                         ('hidden_dim', 'n_heads', 'encoder_layers', 'decoder_layers',
                          'ffn_dim', 'dropout', 'horizon', 'vision_backbone')},
        'initialization': 'random policy head with the verified ImageNet ResNet18 backbone; '
                          'not a trained model',
        'backbone_cache': cache,
        'size': size,
        'latency_ms': latency,
        'peak_vram': vram,
        'budget_verdict': verdict,
        'source_closure_digest': protocol_mod.digest(protocol_mod.source_closure()),
        'note': 'measured, not estimated; closed-loop quality is not measured here and no '
                'statement about task performance may be drawn from this probe',
    }
    return report, model


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default=str(
        ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--rounds', type=int, default=None)
    parser.add_argument('--warmups', type=int, default=None)
    parser.add_argument('--measurements', type=int, default=None)
    parser.add_argument('--out', default=None)
    args = parser.parse_args(argv)

    from research.deployment_efficiency import g05_protocol as protocol_mod
    from research.deployment_efficiency.g05_contract import NormalizationContract
    protocol = protocol_mod.load_protocol(args.protocol)
    drifted = protocol_mod.check_source_closure(protocol['source_closure'])
    if drifted:
        raise SystemExit('source closure drift before measurement: '
                         f'{drifted}; rebuild the protocol so the recorded digest '
                         'matches the code that produced the numbers')
    contract = NormalizationContract.from_protocol(protocol)
    report, _model = probe(protocol, contract, device=args.device, rounds=args.rounds,
                           warmups=args.warmups, measurements=args.measurements)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                        encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['budget_verdict']['passed'] else 4


if __name__ == '__main__':
    raise SystemExit(main())
