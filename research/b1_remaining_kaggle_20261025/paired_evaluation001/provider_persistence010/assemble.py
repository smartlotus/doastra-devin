"""Overlay successor010 runtime code on a verified accepted deployment.

Input is the deployment subdirectory, not the packet/model/exchange root. Only
manifest assets and the exact current lifecycle sources are materialized. No
provider operation, environment change, VM preparation or JOB freeze occurs.
"""
import argparse
from copy import deepcopy
from importlib import import_module
import json
import math
import os
from pathlib import Path
import shutil

from .entry import source_bindings, verify_sources
from .publisher import PARENT
from research.b1_formal30_20261024.runtime import verify_integration_sources
from research.pusht_formal_act_20261024.portable_unit.manifest import (
    atomic, digest, inside, read, relative, sha, verify,
)

PROVENANCE = 'provider_persistence010_provenance'


def safe_asset(name):
    parts = relative(name).parts
    if (any(part.casefold() in ('.runtime', 'private', '__pycache__') for part in parts)
            or parts[-1].casefold() in ('access.json', 'token.json', 'credentials.json')
            or parts[0] == PROVENANCE):
        raise ValueError('Private/runtime/reserved asset cannot enter deployment: ' + name)
    return name


def verify_provider(original, outer):
    provider = outer['runtime']['b1_provider']
    if (not all(isinstance(provider.get(key), str) and provider[key] for key in ('task_id', 'owner_thread'))
            or provider.get('provider_kind') in ('NONE', 'LOCAL_FILESYSTEM')
            or provider.get('provider_persisted') is False
            or provider.get('fixture_only') is True
            or provider.get('execution_mode') == 'LOCAL_PROTOCOL_FIXTURE'
            or provider.get('deviation') == 'D5_LOCAL_RECEIPTS_ONLY'):
        raise ValueError('Existing actual B1 task/owner binding required')
    seconds = provider['complete_operation_seconds']
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Original finite complete-operation bound required')
    assets = {row['relative_path'] for row in outer['assets']}
    if provider['namespace_path'] not in assets:
        raise ValueError('Original namespace must be a frozen manifest asset')
    namespace = inside(original, provider['namespace_path'])
    record = read(namespace)
    if (sha(namespace) != provider['namespace_sha256'] or record.get('line') != 'b1'
            or record.get('parent_id') != PARENT):
        raise ValueError('Original qualified B1 namespace binding differs')
    directory = inside(original, provider['module_directory'])
    for name, expected in provider['source_sha256'].items():
        rel = directory.relative_to(original).as_posix() + '/' + name
        if Path(name).name != name or rel not in assets or sha(inside(directory, name)) != expected:
            raise ValueError('Original T1 module source binding differs')
    return deepcopy(provider)


def assemble(original, destination, *, expected_manifest_sha256, min_free_bytes, max_copy_bytes):
    """Create a fresh prospective deployment, retaining a partial failure intact.

    Non-code assets are hardlinked when possible. Every byte copied (including
    code and provenance) consumes max_copy_bytes and preserves min_free_bytes.
    Hardlinked input files must remain immutable after assembly, just as in the
    existing native build_inputs assembler.
    """
    original = Path(original).resolve()
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Absent prospective deployment required; no overwrite')
    destination = destination.resolve()
    if original == destination or original in destination.parents:
        raise ValueError('Destination cannot change the accepted deployment tree')
    for value in (min_free_bytes, max_copy_bytes):
        if type(value) is not int or value <= 0:
            raise ValueError('Explicit positive integer disk floor and copy cap required')
    manifest = original / 'manifest.json'
    if sha(manifest) != expected_manifest_sha256:
        raise ValueError('Host-bound accepted deployment manifest differs')
    outer = verify(original)
    if outer.get('fixture_only') is not False:
        raise ValueError('Accepted nonfixture deployment required')
    provider = verify_provider(original, outer)
    sources = source_bindings()
    files = {safe_asset(row['relative_path']): inside(original, row['relative_path']) for row in outer['assets']}
    for name, expected in sources.items():
        module = import_module(name)
        rel = name.replace('.', '/') + ('/__init__.py' if hasattr(module, '__path__') else '.py')
        safe_asset(rel)
        path = Path(module.__file__).resolve()
        if sha(path) != expected:
            raise ValueError('Actual lifecycle source changed before assembly: ' + name)
        files[rel] = path
    data_contract = safe_asset(outer['cubeplace_contract'])
    if data_contract not in files:
        raise ValueError('Original data contract must remain a manifest asset')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < min_free_bytes:
        raise OSError('Frozen assembly disk floor unmet')
    destination.mkdir(exist_ok=False)
    copied, linked = 0, []

    def reserve(size):
        nonlocal copied
        if copied + size > max_copy_bytes or shutil.disk_usage(destination).free < min_free_bytes + size:
            raise OSError('Frozen assembly copy cap/disk floor unmet')
        copied += size

    def materialize(path, name, *, copy=False):
        target = inside(destination, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if copy or path.suffix.casefold() == '.py':
            reserve(path.stat().st_size)
            shutil.copyfile(path, target)
        else:
            try:
                os.link(path, target)
                linked.append(name)
            except OSError:
                reserve(path.stat().st_size)
                shutil.copyfile(path, target)
        if sha(target) != sha(path):
            raise ValueError('Prospective asset copy differs: ' + name)

    for name, path in sorted(files.items()):
        materialize(path, name)
    materialize(manifest, PROVENANCE + '/ORIGINAL_OUTER.json', copy=True)
    current = deepcopy(outer)
    current.pop('contract_id')
    current['status'] = 'EVALUATION_DEPLOYMENT_ASSEMBLED_NOT_JOB_ADMISSION'
    current['runtime']['b1_integration_source_sha256'] = {
        name: sha(inside(destination, name)) for name in files if name.startswith('research/')}
    current['execution_scope'] = dict(status='EVALUATION_ONLY_NO_OPTIMIZER_UPDATES',
        allowed_model_ids=sorted(f'dose{dose}_seed{seed}' for dose in (30, 120) for seed in (886101, 886102, 886103)),
        optimizer_updates=0)
    provenance = current.setdefault('evaluation_provenance', {})
    provenance['production_sources'] = sources
    provenance['provider_persistence010'] = dict(
        original_outer_contract_id=outer['contract_id'], original_manifest_sha256=expected_manifest_sha256,
        original_data_contract_id=read(inside(original, data_contract))['contract_id'],
        assembly_source_sha256=sha(__file__), provider_calls=0, model_queries=0,
        original_provider_binding_preserved=True)
    asset_paths = [*files, PROVENANCE + '/ORIGINAL_OUTER.json']
    current['assets'] = [dict(relative_path=name, size_bytes=inside(destination, name).stat().st_size,
                              sha256=sha(inside(destination, name))) for name in sorted(asset_paths)]
    current['contract_id'] = digest(current)
    # Validate the prospective bytes and unchanged accepted inputs before the
    # final manifest can exist. A failure retains evidence, never a ready JOB.
    verify(destination, current)
    verify_integration_sources(destination, current)
    verify_sources(destination, current, sources)
    if current['runtime']['b1_provider'] != provider or sha(manifest) != expected_manifest_sha256:
        raise ValueError('Original provider/accepted manifest changed during assembly')
    verify(original)
    raw_size = len((json.dumps(current, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf8'))
    reserve(raw_size)
    atomic(destination / 'manifest.json', current)
    verify(destination)
    return dict(status='PROSPECTIVE_DEPLOYMENT_VERIFIED_NOT_JOB_ADMISSION',
        contract_id=current['contract_id'], manifest_sha256=sha(destination / 'manifest.json'),
        original_manifest_sha256=expected_manifest_sha256, source_bindings=sources,
        copied_bytes=copied, hardlinked_assets=len(linked), provider_calls=0, model_queries=0,
        job_frozen=False, vm_prepared=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--min-free-bytes', required=True, type=int)
    parser.add_argument('--max-copy-bytes', required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(assemble(args.original, args.destination,
        expected_manifest_sha256=args.manifest_sha256, min_free_bytes=args.min_free_bytes,
        max_copy_bytes=args.max_copy_bytes), sort_keys=True))
