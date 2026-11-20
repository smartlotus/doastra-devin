"""Build the v3 ModelScope binding for the 5000 revision.

Runs on the instance from the repository root.  It stages the pinned durable store,
probes the NAS for real, hashes only real bytes, and writes a write-once binding.  It
never imports torch, never touches the GPU and never starts training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from . import (DISK_MINIMUM_FREE_BYTES, SCHEMA_BINDING, SCHEMA_V2, UPDATES_5000)
from .engine_integrity import TRACKED, check_engine
from .gate import load_gate, read_json, sha_path, write_json_once
from research.pi0_modelscope_formal_20261030.build_formal_r2 import stage_package


def _grant(root_grant):
    granted = read_json(root_grant)
    if granted.get('cloud_execution_authorized') is not True:
        raise PermissionError('No owner grant for the 5000 contract bytes')
    if granted.get('durable_provider') != 'modelscope_nas':
        raise ValueError('Grant names a different durable provider')
    if granted.get('hub_upload_of_weights_or_code') is not False:
        raise ValueError('Grant must keep the owner fence against publishing weights or code')
    if not isinstance(granted.get('scope'), str) or not granted['scope'].strip():
        raise ValueError('Grant must name the scope it authorizes')
    if not granted.get('durable_object_root'):
        raise ValueError('Grant must name the NAS object root it authorizes')
    return granted


def build(package, project, contract, data_binding, source_manifest, qualification,
          amd_binding, grant, data_root, session_id, session_start_epoch,
          session_start_source, deadline_epoch, reserve, minimum_free_bytes, output):
    package = Path(package).resolve()
    project = Path(project).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Bindings are evidence; choose a new output path')
    gate = load_gate(contract, data_binding, source_manifest)
    granted = _grant(grant)
    if granted.get('contract_sha256') != gate.contract_sha:
        raise PermissionError('Grant authorizes different contract bytes')
    if granted.get('updates') not in (None, UPDATES_5000):
        raise ValueError('Grant names a different update budget')
    if granted.get('checkpoint_schedule') not in (None, list(gate.schedule)):
        raise ValueError('Grant names a different checkpoint schedule')
    if granted.get('source_manifest_sha256') not in (None, gate.source_manifest_sha):
        raise ValueError('Grant names a different source manifest')
    if reserve < 1200:
        raise ValueError('The frozen closeout reserve is at least 1200 s')
    if deadline_epoch <= time.time():
        raise ValueError('The declared session deadline is already in the past')
    if minimum_free_bytes < gate.disk_minimum_free_bytes:
        raise ValueError('The binding cannot lower the contract disk floor')
    if Path(data_root).is_absolute() or '..' in Path(data_root).parts:
        raise ValueError('data_root must be a contained package-relative directory')
    storage, observation = stage_package(package, project, granted['durable_object_root'],
                                         session_id, deadline_epoch, minimum_free_bytes)
    required = {
        'MODELSCOPE_STORAGE.json', 'NAMESPACE.json', 'durable_store.py',
        'BACKEND_BINDING.json', 'OBSERVATION_CONTRACT.json', 'TOKENIZER_FILES.json',
        'base/config.json', 'ASSET_REVISIONS.json', 'ENVIRONMENT_SOURCE_LOCK.json',
    }
    missing = sorted(name for name in required if not (package / name).is_file())
    if missing:
        raise FileNotFoundError('Package is missing ' + ', '.join(missing))
    if sha_path(package / 'BACKEND_BINDING.json') != gate.native_backend_sha:
        raise ValueError('BACKEND_BINDING.json differs from DATA_BINDING')
    if sha_path(package / 'OBSERVATION_CONTRACT.json') != gate.observation_contract_sha:
        raise ValueError('OBSERVATION_CONTRACT.json differs from DATA_BINDING')
    if not (package / data_root / 'manifest.json').is_file():
        raise FileNotFoundError('Data root does not hold manifest.json')
    revision = Path(__file__).resolve().parent
    native_dir = project / 'research/pi0_modelscope_native_20261028'
    adapter_sources = {path.name: sha_path(path) for path in sorted(revision.glob('*.py'))}
    native_sources = {path.name: sha_path(path) for path in sorted(native_dir.glob('*.py'))}
    frozen_sources = {}
    for relative, (expected_bytes, expected_sha) in TRACKED.items():
        path = package / relative
        measured_bytes, measured_sha = path.stat().st_size, sha_path(path)
        if (measured_bytes, measured_sha) != (expected_bytes, expected_sha):
            raise ValueError('Frozen training-kernel source changed: ' + relative)
        frozen_sources[relative] = measured_sha
    integrity = check_engine(package, source_manifest_path=gate.source_manifest_path)
    if integrity['status'] != 'UNCHANGED':
        raise ValueError('Engine integrity check failed: ' + integrity['status'])
    if adapter_sources != {path.name: sha_path(path) for path in sorted(revision.glob('*.py'))}:
        raise AssertionError('Formal revision inventory drifted while building')
    if frozen_sources != {path: sha_path(package / path) for path in TRACKED}:
        raise AssertionError('Frozen sources drifted while building')
    binding = dict(
        schema=SCHEMA_BINDING, provider='modelscope', session_id=session_id,
        project=str(project), updates=UPDATES_5000, hard_cap=UPDATES_5000,
        checkpoint_schema=SCHEMA_V2, checkpoint_schedule=list(gate.schedule),
        scientific_contract_sha256=gate.contract_sha,
        data_binding_sha256=gate.data_binding_sha,
        source_manifest_sha256=gate.source_manifest_sha,
        source_manifest_canonical_sha256=gate.source_manifest_canonical_sha,
        data_manifest_sha256=gate.data_manifest_sha, stats_sha256=gate.stats_sha,
        base_sha256=gate.base_sha, base_bytes=gate.base_bytes,
        data_root=data_root,
        qualification_run=str(Path(qualification).resolve()),
        amd_native_binding=dict(path=str(Path(amd_binding).resolve()),
                                sha256=sha_path(amd_binding)),
        native_backend_sha256=gate.native_backend_sha,
        observation_contract_sha256=gate.observation_contract_sha,
        source_and_asset_sha256={name: sha_path(package / name) for name in sorted(required)},
        provider_observation=dict(path=str(package / 'NAS_PROBE.json'),
                                  sha256=sha_path(package / 'NAS_PROBE.json'),
                                  session_id=session_id, provider=observation['provider']),
        execution_grant=dict(path=str(Path(grant).resolve()), sha256=sha_path(grant)),
        adapter_sources=adapter_sources, native_adapter_sources=native_sources,
        frozen_sources=frozen_sources,
        frozen_revision_sha256={'admission.py': sha_path(
            project / 'research/pi0_modelscope_formal_20261028/admission.py')},
        minimum_free_bytes=int(minimum_free_bytes),
        session_start_epoch=session_start_epoch, session_start_source=session_start_source,
        deadline_epoch=deadline_epoch, closeout_reserve_seconds=reserve,
        allowance_seconds=round(deadline_epoch - session_start_epoch, 1),
        built_at_epoch=time.time(), durable_object_root=storage['object_root'])
    write_json_once(output, binding)
    return dict(status='FORMAL_5000_BINDING_BUILT_NOT_ADMITTED', output=str(output),
                updates=UPDATES_5000, checkpoint_schedule=list(gate.schedule),
                allowance_seconds=binding['allowance_seconds'],
                hard_worker_deadline=round(
                    min(deadline_epoch, storage['session_expires_at_epoch']) - reserve, 1),
                optimizer_updates=0, model_calls=0, native_calls=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--data-binding', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--qualification', type=Path, required=True)
    parser.add_argument('--amd-binding', type=Path, required=True)
    parser.add_argument('--grant', type=Path, required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--session-id', required=True)
    parser.add_argument('--session-start-epoch', type=float, required=True)
    parser.add_argument('--session-start-source', required=True)
    parser.add_argument('--deadline-epoch', type=float, required=True)
    parser.add_argument('--reserve', type=float, default=1200.0)
    parser.add_argument('--minimum-free-bytes', type=int, default=DISK_MINIMUM_FREE_BYTES)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.package, args.project, args.contract, args.data_binding,
                           args.source_manifest, args.qualification, args.amd_binding,
                           args.grant, args.data_root, args.session_id,
                           args.session_start_epoch, args.session_start_source,
                           args.deadline_epoch, args.reserve, args.minimum_free_bytes,
                           args.output), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
