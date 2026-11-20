"""One-attempt execution adapter for the unchanged B1 offline16 worker.

This module does not allocate resources, install dependencies, or retry a job.
The submitting host must bind one provider version to this single attempt.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

VERSIONS = {'torch': '2.10.0+cu128', 'torchvision': '0.25.0+cu128', 'lerobot': '0.4.4'}
SCOPE_SHA = 'f0ef506cb9e389dbea251209cbef81af4af8cea75185ad16b0b22c2bc14284ec'


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def qualify_runtime():
    """Reject absent CUDA/version drift before the scientific worker's intent."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_UNAVAILABLE_NO_SCIENTIFIC_DISPATCH')
    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if versions != VERSIONS:
        raise ValueError('Original Torch/torchvision/lerobot versions required')
    if torch.version.cuda != '12.8':
        raise ValueError('Original CUDA build required')
    value = float(torch.arange(16, device='cuda', dtype=torch.float32).sum().cpu())
    if value != 120.0:
        raise RuntimeError('CUDA arithmetic qualification failed')
    return {'status': 'CUDA_AND_CORE_VERSIONS_VERIFIED_NOT_SCIENTIFIC_RESULT',
            'versions': versions, 'cuda': torch.version.cuda,
            'device': torch.cuda.get_device_name(0), 'python': platform.python_version(),
            'platform': platform.platform(), 'cuda_sum': value}


def execute(inputs, destination):
    """Caller supplies verified immutable inputs and sealed source closure."""
    inputs, destination = Path(inputs).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    state = {'scope_sha256': SCOPE_SHA, 'scientific_dispatch_attempted': False,
             'automatic_replay': False, 'provider_persistence_verified': False}
    output = destination / 'output'
    intent = destination / 'output.INTENT.json'
    try:
        if hashlib.sha256((inputs / 'SCOPE.json').read_bytes()).hexdigest() != SCOPE_SHA:
            raise ValueError('Original frozen offline16 scope required')
        if (destination / 'STOP').exists():
            raise RuntimeError('Scoped STOP before qualification')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        qualification = qualify_runtime()
        write_new(destination / 'QUALIFICATION.json', qualification)
        # Imports themselves do not construct a model. All source hashes must be
        # sealed by the prospective submission package, not rewritten at runtime.
        from research.b1_offline_compare_20261024.worker import run
        from research.b1_offline_compare_20261024.receive import seal_archive
        class Boundary:
            def ensure(self):
                if (destination / 'STOP').exists():
                    raise RuntimeError('Scoped STOP before next query')
        Boundary().ensure()
        state['scientific_dispatch_attempted'] = True
        write_new(destination / 'DISPATCH.json', state)
        try:
            run(inputs, output, Boundary())
        finally:
            if intent.exists():
                sealed = seal_archive(inputs, output, intent, destination / 'RESULTS.tar')
                write_new(destination / 'RESULT_TRANSPORT.json', sealed)
        if not intent.exists():
            raise ValueError('Worker returned without its original attempt intent')
        if sealed['audit']['status'] != 'LOCAL_COMPLETE_RESULT_VERIFIED_NOT_RUNTIME_ACCEPTANCE':
            raise ValueError('Worker returned without a complete audited result')
        state['status'] = 'WORKER_COMPLETED_LOCAL_ARCHIVE_NOT_PROVIDER_ACCEPTANCE'
    except BaseException as exc:
        state.update(status=('FAILED_OR_PARTIAL_NO_REPLAY' if state['scientific_dispatch_attempted']
                             else 'PRE_DISPATCH_REJECTED'), error_type=type(exc).__name__)
        write_new(destination / 'TERMINAL.json', state)
        raise
    write_new(destination / 'TERMINAL.json', state)
    return state


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    execute(args.inputs, args.output)
