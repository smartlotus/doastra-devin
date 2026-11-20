"""Stage the ModelScope NAS provider into a package root and build the v2 formal binding.

Runs on the instance from the repository root.  It only reads real bytes and writes declarations
about them: it never imports torch, never touches the GPU and never runs a model, so a failed build
costs seconds and can be retried inside the same session window.  A completed binding is never
overwritten - a new attempt is a new output path, so the evidence of what was admitted stays put.
"""
from pathlib import Path
import argparse
import json
import shutil
import time

from research.pi0_modelscope_formal_20261028 import admission as frozen
from research.pi0_modelscope_formal_20261028.admission import read, sha
from research.pi0_modelscope_formal_20261030.admission_r2 import PROVIDER_ASSETS, SCIENCE_ASSETS
from research.pi0_modelscope_formal_20261030.storage_r2 import DURABLE_STORE_SHA256, TIER, NasProvider


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    temp = Path(path).with_name(Path(path).name + '.pending')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temp.replace(path)
    return Path(path)


def stage_package(package, project, object_root, session_id, session_expires_at_epoch, minimum_free_bytes):
    """Copy the pinned store in, probe the mount for real, and declare what was observed."""
    package = Path(package)
    staged = package / 'durable_store.py'
    shutil.copyfile(project / 'research/pi0_modelscope_storage_20261030/durable_store.py', staged)
    if sha(staged) != DURABLE_STORE_SHA256:
        raise ValueError('Staged durable store does not match the pinned revision')
    namespace = dict(line='pi0', parent_id=str(Path(object_root).resolve()), transport='modelscope_nas',
                     note='The instance NAS mount; nothing is published and nothing leaves the workspace.')
    write_json(package / 'NAMESPACE.json', namespace)
    provider = NasProvider(namespace['parent_id'])
    observation = provider.probe()
    observation['session_id'] = session_id
    probe_path = write_json(package / 'NAS_PROBE.json', observation)
    storage = dict(provider='modelscope_nas', tier=TIER, namespace_sha256=sha(package / 'NAMESPACE.json'),
                   store_sha256=sha(staged), object_root=observation['object_root'],
                   receipt_root=str(Path(namespace['parent_id']) / 'receipts'),
                   minimum_free_bytes=minimum_free_bytes, session_expires_at_epoch=session_expires_at_epoch,
                   hub_upload_of_weights_or_code=False, probe_sha256=sha(probe_path),
                   free_bytes_observed=observation['free_bytes'])
    if storage['free_bytes_observed'] < minimum_free_bytes:
        raise OSError('Mount probe reports ' + str(storage['free_bytes_observed']) + ' free, below the reserve')
    write_json(package / 'MODELSCOPE_STORAGE.json', storage)
    return storage, observation


def build(package, project, contract, qualification, amd_binding, grant, data_root, session_id,
          session_start_epoch, session_start_source, deadline_epoch, reserve, minimum_free_bytes, output):
    package, project = Path(package).resolve(), Path(project).resolve()
    if Path(output).exists():
        raise FileExistsError('Bindings are evidence; choose a new output path')
    if sha(contract) != frozen.CONTRACT_SHA:
        raise ValueError('Only the original science004 contract bytes are admitted')
    granted = read(grant)
    if granted['cloud_execution_authorized'] is not True or granted['contract_sha256'] != frozen.CONTRACT_SHA:
        raise PermissionError('No owner grant for these contract bytes')
    if granted['durable_provider'] != 'modelscope_nas':
        raise ValueError('The grant names a different durable provider')
    storage, observation = stage_package(package, project, grant_nas_root(granted), session_id,
                                         deadline_epoch, minimum_free_bytes)
    required = PROVIDER_ASSETS | SCIENCE_ASSETS | {'ENVIRONMENT_SOURCE_LOCK.json'}
    missing = sorted(name for name in required if not (package / name).is_file())
    if missing:
        raise FileNotFoundError('Package is missing ' + ', '.join(missing))
    revision = Path(__file__).resolve().parent
    native_dir = project / 'research/pi0_modelscope_native_20261028'
    binding = dict(
        schema='pi0.modelscope.formal.binding.v2', provider='modelscope', session_id=session_id,
        project=str(project), scientific_contract_sha256=frozen.CONTRACT_SHA,
        data_manifest_sha256=frozen.MANIFEST, stats_sha256=frozen.STATS, data_root=data_root,
        qualification_run=str(Path(qualification).resolve()),
        amd_native_binding=dict(path=str(Path(amd_binding).resolve()), sha256=sha(amd_binding)),
        source_and_asset_sha256={name: sha(package / name) for name in sorted(required)},
        provider_observation=dict(path=str(package / 'NAS_PROBE.json'), sha256=sha(package / 'NAS_PROBE.json'),
                                  session_id=session_id, provider=observation['provider']),
        execution_grant=dict(path=str(Path(grant).resolve()), sha256=sha(grant)),
        native_adapter_sources={p.name: sha(p) for p in sorted(native_dir.glob('*.py'))},
        adapter_sources={p.name: sha(p) for p in sorted(revision.glob('*.py'))},
        frozen_revision_sha256={'admission.py': sha(project / 'research/pi0_modelscope_formal_20261028/admission.py')},
        session_start_epoch=session_start_epoch, session_start_source=session_start_source,
        deadline_epoch=deadline_epoch, closeout_reserve_seconds=reserve,
        allowance_seconds=round(deadline_epoch - session_start_epoch, 1),
        built_at_epoch=time.time(), durable_object_root=storage['object_root'])
    if binding['native_adapter_sources'] != {p.name: sha(p) for p in sorted(native_dir.glob('*.py'))}:
        raise AssertionError('native inventory drifted while building')
    write_json(output, binding)
    return dict(status='FORMAL_BINDING_BUILT_NOT_ADMITTED', output=str(output),
                allowance_seconds=binding['allowance_seconds'],
                hard_worker_deadline=round(min(deadline_epoch, storage['session_expires_at_epoch']) - reserve, 1),
                optimizer_updates=0, model_calls=0, native_calls=0)


def grant_nas_root(granted):
    root = granted.get('durable_object_root')
    if not root:
        raise ValueError('The grant must name the NAS object root it authorizes')
    return root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--qualification', type=Path, required=True)
    p.add_argument('--amd-binding', type=Path, required=True)
    p.add_argument('--grant', type=Path, required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--session-id', required=True)
    p.add_argument('--session-start-epoch', type=float, required=True)
    p.add_argument('--session-start-source', required=True)
    p.add_argument('--deadline-epoch', type=float, required=True)
    p.add_argument('--reserve', type=float, default=1200.0)
    p.add_argument('--minimum-free-bytes', type=int, default=15 * 1024 ** 3)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.reserve < 1200:
        p.error('the frozen closeout reserve is at least 1200 s')
    if a.deadline_epoch <= time.time():
        p.error('the declared session deadline is already in the past')
    print(json.dumps(build(a.package, a.project, a.contract, a.qualification, a.amd_binding, a.grant,
                           a.data_root, a.session_id, a.session_start_epoch, a.session_start_source,
                           a.deadline_epoch, a.reserve, a.minimum_free_bytes, a.output), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
