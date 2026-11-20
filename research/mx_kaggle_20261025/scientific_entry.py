"""Bind mounted inputs in the original MX job process; not a cloud launcher.

The admitted caller still owns finite execution, Drive access exchanges, final
publication and provider release. This module does not replace those services.
"""
import argparse
import os
from pathlib import Path
import sys

from . import environment, mounted_inputs

JOB = 'research/act_time_mix_20261021/formal_v1/job.py'
SELF = 'research/mx_kaggle_20261025/scientific_entry.py'


def binding(preparation, plan_sha, config_path, config_sha):
    """Read an actual completed preparation and a caller-frozen original config."""
    work = Path(preparation).resolve()
    final = environment.read(work / 'CLOUD_PREPARATION_FINAL.json')
    prepared = environment.read(work / 'PREPARED_INPUTS.json')
    execution = final['execution']
    if (final['status'] != 'MX_CLOUD_INPUTS_PREPARED'
            or final['prepared'] != prepared
            or execution['status'] != 'PREPARATION_EXITED'
            or execution['returncode'] != 0 or execution['group_closed'] is not True):
        raise ValueError('Completed owned preparation tree required')
    if (execution != environment.read(work / 'control/EXIT.json')
            or environment.read(work / 'control/GROUP_CLOSED.json')['live_group_members'] != []):
        raise ValueError('Actual preparation closeout receipts differ')
    package = work / 'package'
    python = work / 'joint_environment/venv/bin/python'  # Keep the venv symlink.
    restored = prepared['environment']
    if (prepared['status'] != 'MX_CLOUD_PREPARATION_READY_PREFIX_REQUIRED'
            or prepared['environment_plan_sha256'] != plan_sha
            or prepared['package'] != str(package)
            or restored['status'] != 'MX_JOINT_ENVIRONMENT_RESTORED_NATIVE_PREFIX_REQUIRED'
            or restored['contract_sha256'] != environment.CONTRACT_SHA
            or restored['python'] != str(python)
            or restored['child_environment'] != environment.CHILD_ENV):
        raise ValueError('Preparation package or locked environment differs')
    environment.verify_packet(package, plan_sha)
    plan = environment.read(package / 'MX_ENVIRONMENT.json')
    if environment.sha(Path(__file__)) != plan['files'][SELF]['sha256']:
        raise ValueError('Executing scientific entry differs from frozen packet')
    if environment.read(package / 'MX_MOUNTED_READY.json') != prepared['inputs']:
        raise ValueError('Prepared original input receipt differs')
    config_path = Path(config_path).resolve()
    if (not isinstance(config_sha, str) or len(config_sha) != 64
            or environment.sha(config_path) != config_sha):
        raise ValueError('Caller-frozen original job config required')
    config = environment.read(config_path)
    if (config['package_root'] != str(package) or config['contract_path'] != 'MX_CONTRACT.json'
            or config['contract_sha256'] != environment.CONTRACT_SHA):
        raise ValueError('Original job package or contract differs')
    run = Path(config['run_root']).resolve()
    if run == package or package in run.parents or run in package.parents:
        raise ValueError('Scientific run must be separate from prepared package')
    if (work / 'STOP').exists() or (run / 'STOP').exists():
        raise RuntimeError('STOP before scientific entry')
    return work, package, python, config_path


def command(preparation, plan_sha, config_path, config_sha):
    """Return a bound command for the admitted lifecycle, without starting it."""
    work, package, python, config_path = binding(preparation, plan_sha, config_path, config_sha)
    return dict(argv=[str(python), '-B', '-m', 'research.mx_kaggle_20261025.scientific_entry',
                     '--preparation', str(work), '--plan-sha', plan_sha,
                     '--config', str(config_path), '--config-sha', config_sha],
                cwd=str(package), env=dict(os.environ, **environment.CHILD_ENV, PYTHONPATH=str(package)))


def execute(preparation, plan_sha, config_path, config_sha):
    work, package, python, config_path = binding(preparation, plan_sha, config_path, config_sha)
    environment.require_runtime()
    # resolve() on sys.executable would erase the distinction from system Python.
    if (Path(os.path.abspath(sys.executable)) != python
            or Path(sys.prefix).resolve() != python.parent.parent):
        raise ValueError('Run the original job in the prepared locked venv')
    if any(os.environ.get(k) != v for k, v in environment.CHILD_ENV.items()):
        raise ValueError('Original child environment overrides required')
    mounted_inputs.bind(package, plan_sha)
    from research.act_time_mix_20261021.formal_v1 import job
    if Path(job.__file__).resolve() != package / JOB:
        raise ValueError('Original job must import from the prepared package')
    # Original job owns prefix no-replay, resume, credentials, publication,
    # training and evaluation. Its result is returned without reclassification.
    return job.execute(config_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preparation', required=True); p.add_argument('--plan-sha', required=True)
    p.add_argument('--config', required=True); p.add_argument('--config-sha', required=True)
    a = p.parse_args()
    result = execute(a.preparation, a.plan_sha, a.config, a.config_sha)
    # Do not print credentials or the caller's job config.
    print(result)


if __name__ == '__main__':
    main()
