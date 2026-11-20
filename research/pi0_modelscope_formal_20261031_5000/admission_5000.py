"""Admission for the 5000 revision: the 250 identity checks plus the 5000 pins.

The frozen 250 admission is imported, never edited.  This module repeats its
identity checks against the 5000 gate bundle, requires the v3 binding to name the
exact 5000 contract/data-binding/source-manifest bytes and the unmodified training
kernel, and points the provider clauses at the ModelScope NAS records.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import sys

from . import CLOSEOUT_RESERVE_SECONDS, SCHEMA_BINDING, SCHEMA_V2, UPDATES_5000
from .engine_integrity import TRACKED, check_engine
from .gate import digest, git_state, load_gate, resolve_profile, sha_path
from research.pi0_modelscope_formal_20261028.admission import LOCK_SHA, check_qualification, read
from research.pi0_modelscope_formal_20261030.admission_r2 import (PROVIDER_ASSETS,
                                                                 SCIENCE_ASSETS,
                                                                 SessionBoundary,
                                                                 execution_grant,
                                                                 provider_observation)


def identity_for(root, gate, binding, binding_path):
    root = Path(root).resolve()
    project = Path(binding['project']).resolve()
    return dict(
        schema='pi0.common96.identity.v2', updates=gate.updates,
        scientific_contract_sha256=gate.contract_sha,
        data_binding_sha256=gate.data_binding_sha,
        source_manifest_sha256=gate.source_manifest_sha,
        source_manifest_canonical_sha256=gate.source_manifest_canonical_sha,
        data_manifest_sha256=gate.data_manifest_sha,
        stats_sha256=gate.stats_sha,
        base_sha256=gate.base_sha,
        recipe_sha256=digest(gate.contract['training']),
        tokenizer_sha256=sha_path(root / 'TOKENIZER_FILES.json'),
        config_sha256=sha_path(root / 'base/config.json'),
        native_backend_sha256=sha_path(root / 'BACKEND_BINDING.json'),
        observation_contract_sha256=sha_path(root / 'OBSERVATION_CONTRACT.json'),
        environment_lock_sha256=sha_path(root / 'ENVIRONMENT_SOURCE_LOCK.json'),
        package_source_sha256=digest(binding['source_and_asset_sha256']),
        adapter_sources_sha256=digest(binding['adapter_sources']),
        binding_sha256=sha_path(binding_path),
        git=git_state(project))


def source_manifest_payload(gate, binding):
    git = git_state(Path(binding['project']).resolve())
    return dict(path=str(gate.source_manifest_path), sha256=gate.source_manifest_sha,
                canonical_sha256=gate.source_manifest_canonical_sha,
                bytes=gate.source_manifest_path.stat().st_size,
                git_commit=git['commit'], git_dirty=git['dirty'],
                adapter_sources_sha256=digest(binding['adapter_sources']),
                frozen_sources_sha256=digest(binding['frozen_sources']))


def _check_inventory(directory, recorded, label):
    actual = {path.name: sha_path(path) for path in sorted(Path(directory).glob('*.py'))}
    if set(recorded) != set(actual):
        raise ValueError(label + ' inventory differs from the bound *.py set')
    for name, digest_value in recorded.items():
        if actual[name] != digest_value:
            raise ValueError(label + ' source changed: ' + name)


def validate(root, binding_path, contract_path, data_binding_path, source_manifest_path,
             *, check_native=True):
    root = Path(root).resolve()
    binding_path = Path(binding_path).resolve()
    gate = load_gate(contract_path, data_binding_path, source_manifest_path)
    profile = resolve_profile(UPDATES_5000, contract_path, gate=gate)
    binding = read(binding_path)
    if binding.get('schema') != SCHEMA_BINDING or binding.get('provider') != 'modelscope' \
            or not binding.get('session_id'):
        raise ValueError('Explicit ModelScope 5000 binding (v3) required')
    if binding.get('updates') != UPDATES_5000 or binding.get('hard_cap') != UPDATES_5000:
        raise ValueError('Binding does not carry the 5000 update budget')
    if tuple(binding.get('checkpoint_schedule', [])) != gate.schedule:
        raise ValueError('Binding checkpoint schedule differs from the contract')
    if binding.get('checkpoint_schema') != SCHEMA_V2:
        raise ValueError('Binding does not use the v2 full-state schema')
    if binding.get('scientific_contract_sha256') != gate.contract_sha:
        raise ValueError('Binding names different contract bytes')
    if binding.get('data_binding_sha256') != gate.data_binding_sha:
        raise ValueError('Binding names different DATA_BINDING bytes')
    if binding.get('source_manifest_sha256') != gate.source_manifest_sha:
        raise ValueError('Binding names different SOURCE_MANIFEST bytes')
    if binding.get('source_manifest_canonical_sha256') != gate.source_manifest_canonical_sha:
        raise ValueError('Binding names a different canonical source manifest')
    if binding.get('data_manifest_sha256') != gate.data_manifest_sha or \
            binding.get('stats_sha256') != gate.stats_sha:
        raise ValueError('Binding names different common96 data/statistics')
    if binding.get('base_sha256') != gate.base_sha or \
            int(binding.get('base_bytes', -1)) != gate.base_bytes:
        raise ValueError('Binding names a different Base weight identity')
    if int(binding.get('minimum_free_bytes', -1)) < gate.disk_minimum_free_bytes:
        raise ValueError('Binding disk floor is below the contract floor')
    if float(binding.get('closeout_reserve_seconds', 0)) < CLOSEOUT_RESERVE_SECONDS:
        raise ValueError('Binding closeout reserve is below 1200 s')
    project = Path(binding['project']).resolve()
    if sha_path(root / 'ENVIRONMENT_SOURCE_LOCK.json') != LOCK_SHA or \
            sha_path(project / 'plans/pi0_min_train_20261021/ENVIRONMENT_SOURCE_LOCK.json') != LOCK_SHA:
        raise ValueError('Original upstream lock required')
    required = PROVIDER_ASSETS | SCIENCE_ASSETS | {'ENVIRONMENT_SOURCE_LOCK.json'}
    if not required <= binding['source_and_asset_sha256'].keys():
        raise ValueError('Required provider/science assets missing from the binding')
    for name, wanted in binding['source_and_asset_sha256'].items():
        path = (root / name).resolve()
        path.relative_to(root)
        if sha_path(path) != wanted:
            raise ValueError('Bound package changed: ' + name)
    if sha_path(root / 'BACKEND_BINDING.json') != gate.native_backend_sha or \
            sha_path(root / 'OBSERVATION_CONTRACT.json') != gate.observation_contract_sha:
        raise ValueError('Native backend / observation contract differ from DATA_BINDING')
    if binding['source_manifest_sha256'] != sha_path(gate.source_manifest_path):
        raise ValueError('Binding source manifest hash is not the file on disk')
    _check_inventory(Path(__file__).resolve().parent, binding.get('adapter_sources', {}),
                     'formal revision')
    native_dir = project / 'research/pi0_modelscope_native_20261028'
    _check_inventory(native_dir, binding.get('native_adapter_sources', {}), 'native adapter')
    if set(binding.get('frozen_sources', {})) != set(TRACKED):
        raise ValueError('Frozen training-kernel inventory differs')
    for relative, wanted in binding['frozen_sources'].items():
        path = (root / relative).resolve()
        path.relative_to(root)
        if sha_path(path) != wanted:
            raise ValueError('Frozen training-kernel source changed: ' + relative)
    frozen_revision = binding.get('frozen_revision_sha256', {})
    if sha_path(project / 'research/pi0_modelscope_formal_20261028/admission.py') != \
            frozen_revision.get('admission.py'):
        raise ValueError('The pinned 250 admission this revision measures against changed')
    integrity = check_engine(root, source_manifest_path=gate.source_manifest_path)
    if integrity['status'] != 'UNCHANGED':
        raise ValueError('Engine integrity check failed: ' + integrity['status'])
    grant = execution_grant(binding, gate.contract_sha)
    if grant.get('updates') not in (None, UPDATES_5000):
        raise ValueError('Grant names a different update budget')
    if grant.get('checkpoint_schedule') not in (None, list(gate.schedule)):
        raise ValueError('Grant names a different checkpoint schedule')
    if grant.get('source_manifest_sha256') not in (None, gate.source_manifest_sha):
        raise ValueError('Grant names a different source manifest')
    observation = provider_observation(root, binding)
    storage = read(root / 'MODELSCOPE_STORAGE.json')
    if grant.get('durable_object_root') not in (None, storage['object_root']):
        raise ValueError('Grant and provider declaration name different object roots')
    boundary = SessionBoundary(root, binding)
    boundary.before_phase()
    qb = check_qualification(binding['qualification_run'], project)
    if (qb['base_sha256'], qb['data_manifest_sha256'], qb['stats_sha256']) != \
            (gate.base_sha, gate.data_manifest_sha, gate.stats_sha):
        raise ValueError('Qualified scientific identities differ')
    for name in ('base/config.json', 'TOKENIZER_FILES.json', 'ASSET_REVISIONS.json',
                 'ENVIRONMENT_SOURCE_LOCK.json'):
        if sha_path(root / name) != sha_path(Path(qb['assets']) / name):
            raise ValueError('Formal assets differ from qualification')
    ref = binding['amd_native_binding']
    if sha_path(ref['path']) != ref['sha256']:
        raise ValueError('AMD native binding bytes differ')
    amd = read(ref['path'])
    if amd.get('schema') != 'pi0.amd.native.python.binding.v1' or \
            Path(amd['preflight']).resolve() != Path(qb['environment']).resolve():
        raise ValueError('Native migration must bind the same qualified HIP preflight')
    data_root = (root / binding['data_root']).resolve()
    data_root.relative_to(root)
    if shutil.disk_usage(root).free < gate.disk_minimum_free_bytes:
        raise OSError('Free space is below the contract minimum on the package volume')
    if shutil.disk_usage(storage['object_root']).free < gate.disk_minimum_free_bytes:
        raise OSError('Free space is below the contract minimum on the durable object root')
    if binding['session_id'] != observation['session_id']:
        raise ValueError('Binding session and provider observation differ')
    if check_native:
        if sys.platform != 'linux':
            raise RuntimeError('Linux before actual HIP environment admission')
        from research.pi0_modelscope_native_20261028.gate import precompute
        native = precompute(root, read(root / 'OBSERVATION_CONTRACT.json'), amd)
        if native['status'] != 'AMD_NATIVE_ENVIRONMENT_BOUND_NOT_REPLAYED':
            raise ValueError('Versioned AMD native environment not admitted')
    identity = identity_for(root, gate, binding, binding_path)
    return dict(gate=gate, profile=profile, binding=binding, boundary=boundary,
                qualification=qb, grant=grant, identity=identity,
                source_manifest=source_manifest_payload(gate, binding),
                native_gate=('DEFERRED_TO_WORKER' if not check_native else 'ADMITTED'))
