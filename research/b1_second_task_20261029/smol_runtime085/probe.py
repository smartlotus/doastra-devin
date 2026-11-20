"""Bounded Linux runtime + Smol policy class/config probe; never constructs a model.

No install/download/provider APIs. Root must execute in an admitted restored VM.
This entry intentionally does not consume weights, data, or native simulators.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import signal
import sys
import time

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def overlay_digest(path):
    """Digest an isolated two-distribution overlay; reject unbounded/linked trees."""
    path = Path(path).resolve()
    expected = {'transformers': '4.57.6', 'tokenizers': '0.22.2'}
    found = {d.metadata['Name'].lower(): d.version for d in md.distributions(path=[str(path)])}
    if found != expected:
        raise ValueError('Overlay must contain only the two exact additions')
    total = 0
    records = []
    allowed = {'transformers', 'tokenizers', 'transformers-4.57.6.dist-info', 'tokenizers-0.22.2.dist-info', 'bin'}
    for p in sorted(path.rglob('*')):
        if p.is_symlink() or p.relative_to(path).parts[0] not in allowed:
            raise ValueError('Unexpected overlay member')
        if p.is_file():
            total += p.stat().st_size
            if total > 400_000_000 or len(records) >= 20000:
                raise ValueError('Overlay exceeds bounded inventory')
            records.append([p.relative_to(path).as_posix(), p.stat().st_size, sha(p)])
    return hashlib.sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()

def validate_receipt(r, contract, contract_path, source_path):
    if r.get('owner') != 'Root' or r.get('stage') != contract['stage']:
        raise ValueError('Explicit Root runtime stage receipt required')
    if r.get('contract_sha256') != sha(contract_path) or r.get('probe_sha256') != sha(source_path):
        raise ValueError('Source/contract identity mismatch')
    now = time.time()
    if not now - 600 <= r.get('issued_epoch', 0) <= now or not now < r.get('expires_epoch', 0) <= now + 600:
        raise ValueError('Receipt is stale or expiry invalid')
    for k in ['runtime_id', 'single_writer_evidence', 'storage_reserve_evidence', 'quota_evidence', 'release_boundary', 'restored_asset_hash_receipt']:
        if not isinstance(r.get(k), str) or not r[k].strip():
            raise ValueError('Missing admission evidence: ' + k)
    if r.get('wall_seconds') != 120 or r.get('optimizer_updates') != 0 or r.get('model_constructions') != 0:
        raise ValueError('Budget mismatch')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--contract', required=True)
    p.add_argument('--receipt', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--stop', required=True)
    p.add_argument('--overlay', required=True)
    args = p.parse_args()
    contract = read(args.contract)
    receipt = read(args.receipt)
    validate_receipt(receipt, contract, args.contract, __file__)
    if platform.system() != 'Linux' or sys.version_info[:2] != (3, 13) or not sys.flags.isolated:
        raise ValueError('Requires isolated Linux CPython3.13 runtime')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Write-once output already exists')
    if Path(args.stop).exists():
        raise RuntimeError('STOP present')
    start = time.monotonic()
    def deadline(*_):
        raise TimeoutError('120s probe deadline')
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(120)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    sys.dont_write_bytecode = True
    def offline_audit(event, _args):
        if event in ('socket.connect', 'socket.connect_ex', 'socket.sendto', 'socket.getaddrinfo'):
            raise RuntimeError('Network disabled in runtime probe')
    sys.addaudithook(offline_audit)
    result = dict(stage=contract['stage'], status='FAIL', model_constructions=0,
                  optimizer_updates=0, native_steps=0, model_forward=False)
    try:
        digest = overlay_digest(args.overlay)
        if digest != receipt.get('overlay_tree_sha256') or str(Path(args.overlay).resolve()) != receipt.get('overlay_path'):
            raise ValueError('Root overlay identity mismatch')
        sys.path.insert(0, str(Path(args.overlay).resolve()))
        result['overlay_tree_sha256'] = digest
        versions = {n: md.version(n) for n in contract['expected_versions']}
        if versions != contract['expected_versions']:
            raise ValueError('Restored distribution versions differ')
        result['versions'] = versions
        from packaging.requirements import Requirement
        conflicts = []
        for parent in versions:
            for text in md.requires(parent) or []:
                req = Requirement(text)
                if req.marker and not req.marker.evaluate({'extra': ''}):
                    continue
                try:
                    version = md.version(req.name)
                except md.PackageNotFoundError:
                    version = None
                if version is None or not req.specifier.contains(version, prereleases=True):
                    conflicts.append(dict(parent=parent, requirement=text, installed=version))
        result['base_metadata_conflicts'] = conflicts
        if conflicts:
            raise ValueError('Base dependency metadata conflicts; frozen environment retained')
        import torch
        import torchvision
        if torch.version.cuda != '12.8' or not torch.cuda.is_available():
            raise ValueError('CUDA12.8 device unavailable')
        if 'T4' not in torch.cuda.get_device_name(0):
            raise ValueError('Expected T4 device')
        # Selected class import reaches lazy transformers modeling dependencies.
        # Importing a class is not model construction or a forward call.
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
        config = SmolVLAConfig(device='cuda')
        result['config_type'] = config.type
        result['policy_class'] = SmolVLAPolicy.__module__ + '.' + SmolVLAPolicy.__name__
        result['processor_factory_imported'] = callable(make_smolvla_pre_post_processors)
        result['device'] = torch.cuda.get_device_name(0)
        result['torchvision'] = torchvision.__version__
        if Path(args.stop).exists():
            raise RuntimeError('STOP present after imports')
        result['status'] = 'RUNTIME_CLASS_CONFIG_PASS_NOT_MODEL_READY'
    except Exception as e:
        result.update(error_type=type(e).__name__, error=str(e)[:4000])
    finally:
        signal.alarm(0)
        result['elapsed_seconds'] = time.monotonic() - start
        result['contract_sha256'] = sha(args.contract)
        result['probe_sha256'] = sha(__file__)
        encoded = json.dumps(result, indent=2)
        if len(encoded.encode()) > contract['budget']['output_bytes']:
            raise RuntimeError('Output cap exceeded')
        with output.open('x', encoding='utf-8') as f:
            f.write(encoded + '\n')
    return 0 if result['status'].startswith('RUNTIME_CLASS_CONFIG_PASS') else 2

if __name__ == '__main__':
    sys.exit(main())
