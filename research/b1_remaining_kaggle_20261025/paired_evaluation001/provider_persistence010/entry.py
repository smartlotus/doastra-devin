"""Fresh successor010 job on an already prepared VM; no provisioning or retry."""
import argparse
from importlib import import_module
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time

from ..job_prepare004.block_job import MODELS
from ..job_prepare004.entry_block import CELL_WALL, immutable, read, sha, verify_environment
from ..native_matrix001 import production_hooks
from ..native_matrix001.contract import verify_diagnostic
from ..native_matrix001.deployment_binding import verify_deployment
from ..native_matrix001.evaluation_job import HISTORICAL, run_job
from ..native_matrix001.model_diagnostics import inputs as verify_teacher_inputs
from ..successor_scope010.scope import verify_successor
from research.b1_cloud_eval_20261021.adapter import verify_package
from research.b1_formal30_20261024.runtime import create, verify_integration_sources
from .hooks import ProviderBlockHooks
from .publisher import Publisher


def source_bindings():
    """Exact current lifecycle closure including this adapter and its parents."""
    names = set(production_hooks.source_bindings())
    names.add('research.b1_cloud_eval_20261021.adapter')
    prefix = __package__.rsplit('.', 1)[0]
    names.update(prefix + '.' + name for name in (
        'provider_persistence010.entry', 'provider_persistence010.publisher',
        'provider_persistence010.hooks', 'successor_scope010.scope',
        'job_prepare004.entry_block', 'job_prepare004.block_job',
        'kaggle_t1_transport001.store_backend', 'kaggle_t1_transport001.contents'))
    for name in list(names):
        names.update('.'.join(name.split('.')[:n]) for n in range(1, len(name.split('.'))))
    result = {}
    for name in sorted(names):
        module = import_module(name)
        if getattr(module, '__file__', None):
            result[name] = sha(module.__file__)
    return result


def verify_sources(package, outer, expected):
    actual = source_bindings()
    if actual != expected:
        raise ValueError('Complete actual successor lifecycle source binding differs')
    assets = {row['relative_path']: row['sha256'] for row in outer['assets']}
    declared = outer['runtime']['b1_integration_source_sha256']
    for name, digest in actual.items():
        module = import_module(name)
        relative = name.replace('.', '/') + ('/__init__.py' if hasattr(module, '__path__') else '.py')
        path = (package / relative).resolve()
        path.relative_to(package)
        if assets.get(relative) != digest or declared.get(relative) != digest or sha(path) != digest:
            raise ValueError('Prospective deployment omits actual lifecycle source: ' + relative)


def verify_exchange(staging, outer):
    value = os.environ.get('B1_EXCHANGE_BASE')
    if not value:
        raise ValueError('Explicit existing B1_EXCHANGE_BASE required')
    base = Path(value).resolve()
    config_path = base / 'JOB_CONFIG.json'
    config, provider = read(config_path), outer['runtime']['b1_provider']
    for record in (staging, config, provider):
        if (record.get('provider_kind') in ('NONE', 'LOCAL_FILESYSTEM')
                or record.get('provider_persisted') is False or record.get('fixture_only') is True
                or record.get('execution_mode') in ('LOCAL_PROTOCOL_FIXTURE', 'OFFLINE_ADAPTER_FIXTURE')
                or record.get('deviation') == 'D5_LOCAL_RECEIPTS_ONLY'):
            raise ValueError('Local/fixture provider binding cannot admit a real successor job')
    endpoint = staging.get('endpoint')
    if (not isinstance(endpoint, str) or not endpoint or endpoint.startswith('LOCAL:')
            or config.get('endpoint') != endpoint or sha(config_path) != staging['exchange_config_sha256']):
        raise ValueError('Actual assigned endpoint/config differs')
    for key in ('task_id', 'owner_thread'):
        if not provider.get(key) or config.get(key) != provider[key]:
            raise ValueError('Actual runtime task/owner differs from prospective deployment')
    if not (base / 'private/access.json').is_file():
        raise ValueError('Existing original worker access projection required')
    return base


def main(job_path, registration_path, staging_path, directory):
    started = time.time()
    if sys.platform != 'linux':
        raise ValueError('Actual prepared Linux VM required')
    directory = Path(directory).absolute()
    if directory.exists() or directory.is_symlink():
        raise FileExistsError('Fresh absent exact run directory required; no replay')
    directory = directory.resolve()
    job, registration, staging = read(job_path), read(registration_path), read(staging_path)
    verify_successor(job, registration)
    if sha(staging_path) != job['staging_sha256']:
        raise ValueError('Frozen staging mapping differs')
    python = Path(staging['python']).resolve()
    if python != Path(sys.executable).resolve() or sha(python) != staging['python_sha256']:
        raise ValueError('Actual running interpreter differs from frozen staging')
    if set(staging['models']) != set(MODELS) or set(job['matrix_blueprint']['models']) != set(MODELS):
        raise ValueError('Six exact staged models required')
    for key in ('max_small_archive_bytes', 'max_result_archive_bytes', 'min_free_bytes'):
        if type(staging[key]) is not int or staging[key] <= 0:
            raise ValueError('Explicit positive frozen storage caps/floor required')
    grace = staging['termination_grace_seconds']
    if (type(grace) not in (int, float) or not math.isfinite(grace)
            or not 0 < grace < min(row['reserved_seconds'] for row in job['diagnostics'].values())):
        raise ValueError('Finite termination reserve must fit the diagnostic bound')
    package = Path(staging['deployment']).resolve()
    if directory == package or package in directory.parents:
        raise ValueError('Run outputs cannot modify the frozen deployment')
    matrix = job['matrix_blueprint']
    for model_id, model in matrix['models'].items():
        outer = verify_deployment(package, matrix, model)
        inference = Path(staging['models'][model_id]).resolve()
        if directory == inference or inference in directory.parents:
            raise ValueError('Run outputs cannot modify frozen model inputs')
        verify_package(inference, model, package / 'native_source/lab/src/manipulation_lab/env.py')
        if read(inference / 'TRAINING_CONTRACT.json')['checkpoint_sha256'] != matrix['checkpoint_sha256'][model_id]:
            raise ValueError('Staged recovery checkpoint differs')
    if outer.get('fixture_only') is not False:
        raise ValueError('Real nonfixture deployment required')
    verify_sources(package, outer, job['production_sources'])
    verify_integration_sources(package, outer)
    template = read(staging['native_template'])
    if (sha(staging['native_template']) != matrix['native_template_sha256']
            or sha(staging['single_scope']) != matrix['original_single_scope_sha256']):
        raise ValueError('Frozen native template/single scope differs')
    verify_environment(outer, template)
    verify_teacher_inputs(staging['teacher_root'], staging['teacher_contract'])
    verify_diagnostic(Path(staging['historical_base']), matrix, HISTORICAL)
    exchange = verify_exchange(staging, outer)
    if directory == exchange or exchange in directory.parents:
        raise ValueError('Run outputs cannot modify the confirmed exchange')
    if shutil.disk_usage(directory.parent).free < staging['min_free_bytes']:
        raise OSError('Frozen output storage floor unmet')
    deadline = started + job['budget']['max_job_seconds']
    minimum = sum(row['reserved_seconds'] for row in job['diagnostics'].values()) + CELL_WALL + job['budget']['closeout_seconds']
    if time.time() + minimum > deadline:
        raise TimeoutError('Original whole-job deadline cannot fit diagnostics and one complete native cell')
    directory.mkdir(parents=True, exist_ok=False)
    immutable(directory / 'ENTRY.json', dict(job_id=job['job_id'], started_epoch=started,
              deadline_epoch=deadline, staging_sha256=sha(staging_path), no_replay=True))
    shutil.copyfile(staging_path, directory / 'STAGING.json')
    if sha(directory / 'STAGING.json') != job['staging_sha256']:
        raise ValueError('Staging changed during entry')
    def stop(signum, frame):
        (directory / 'STOP').touch(exist_ok=True)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    _, boundary = create(package, outer)
    publisher = Publisher.from_boundary(boundary, job['job_id'], directory / 'provider_journal', deadline)
    hooks = ProviderBlockHooks(job, registration, staging, directory,
                              started_epoch=started, python=python, publisher=publisher)
    return run_job(job, registration, directory, hooks, started_epoch=started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('job', 'registration', 'staging', 'run'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    result = main(args.job, args.registration, args.staging, args.run)
    print(result['status'])
    raise SystemExit(0 if result['error'] is None else 2)
