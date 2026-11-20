"""Immutable finite-child bindings. No provider calls and no model imports."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

POLICY = 'NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS'
ACT_OWNER = '01a15f00-677a-7382-b9ae-2cfbdee04592'
ACT_CASE_SHA = '75f9a23192194ba6485f98beb2c96a48ad7563a5c91b8d9107c7dedd6da0592d'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def exact(path, reference):
    path = Path(path)
    if path.stat().st_size != reference['bytes'] or sha(path) != reference['sha256']:
        raise ValueError('Frozen file differs: ' + path.name)


def extract(archive, target):
    """Extract regular files only, refusing duplicates, links and traversal."""
    target = Path(target).resolve()
    target.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            name = member.name.replace('\\', '/')
            p = Path(name)
            if not member.isfile() or p.is_absolute() or '..' in p.parts or ':' in name:
                raise ValueError('Unsafe archive member: ' + name)
            dest = (target / p).resolve(); dest.relative_to(target)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as source, dest.open('xb') as output:
                shutil.copyfileobj(source, output)


def validate(case, owner):
    if case['owner_thread'] != owner:
        raise ValueError('Case owner differs')
    if case['namespace_request'] not in ('act_time', 'mx01') or case['requested_hardware'] != 'T4':
        raise ValueError('This finite adapter binds ACT-TIME or MX T4 cases only')
    if (case['policy_mode'] != POLICY or case['user_time_cap'] != 'NO_USER_CAP'
            or case['user_CU_cap'] != 'NO_USER_CAP' or case['allocation_requests'] != 1
            or case['auto_replacement'] is not False):
        raise ValueError('Exact finite uncapped policy required')
    for name in ('min_free_bytes', 'checkpoint_reserve_bytes', 'max_output_bytes'):
        if type(case['capacity'][name]) is not int or case['capacity'][name] <= 0:
            raise ValueError('Positive capacity required: ' + name)
    for command in case['argv']:
        if not command or command[0] != '{python}' or not all(isinstance(x, str) for x in command):
            raise ValueError('Explicit environment Python argv required')
        for value in command:
            if set(re.findall(r'\{([^{}]+)\}', value)) - {'python', 'package_root', 'bound_spec', 'run_root', 'job_config'}:
                raise ValueError('Unknown argv placeholder')
    return case


def prepare(case_path, expected_sha, owner, package_root, asset_root, output, project_root):
    if sha(case_path) != expected_sha:
        raise ValueError('Immutable case SHA differs')
    case = validate(read(case_path), owner)
    if sha(Path(project_root) / case['contract_path']) != case['contract_sha256']:
        raise ValueError('Original contract SHA differs')
    exact(case['package']['local_path'], case['package'])
    for asset in case.get('external_assets', {}).values():
        if isinstance(asset, dict) and 'path' in asset:
            exact(asset['path'], asset)
    # Reject identity/missing files before creating the prospective binding.
    extract(case['package']['local_path'], package_root)
    package_root = Path(package_root).resolve()
    for name, digest in case['package'].get('members_sha256', {}).items():
        path = (package_root / name).resolve(); path.relative_to(package_root)
        if sha(path) != digest:
            raise ValueError('Package member SHA differs: ' + name)
    spec = copy.deepcopy(case.get('external_assets', {}))
    asset_root = Path(asset_root).resolve(); asset_root.mkdir(parents=True, exist_ok=False)
    for name, asset in spec.items():
        if isinstance(asset, dict) and 'path' in asset:
            source = Path(asset['path']); target = asset_root / (name + source.suffix)
            shutil.copyfile(source, target); exact(target, asset); asset['path'] = str(target)
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    write(output / 'BOUND_SPEC.json', spec)
    shutil.copyfile(case_path, output / 'CASE_BINDING.json')
    write(output / 'PREPARED.json', dict(status='FILES_BOUND_MODEL_NOT_CALLED',
        case_sha256=expected_sha, case_id=case['case_id'], owner_thread=owner,
        package_root=str(package_root), bound_spec=str(output / 'BOUND_SPEC.json'),
        original_contract_sha256=case['contract_sha256'], model_loads=0, optimizer_updates=0))
    return read(output / 'PREPARED.json')


def commands(case, python, package_root, bound_spec, run_root, job_config=''):
    values = dict(python=str(python), package_root=str(package_root), bound_spec=str(bound_spec),
                  run_root=str(run_root), job_config=str(job_config))
    return [[value.format(**values) for value in row] for row in case['argv']]


def preflight(case, python, package_root, bound_spec):
    """Use the original scientific reader; the next operation would load CUDA."""
    argv = commands(case, python, package_root, bound_spec, '')[0]
    if case['namespace_request'] == 'act_time':
        argv[argv.index('A')] = 'preflight'
        index = argv.index('--output'); del argv[index:index+2]
    else:
        argv = [str(python), '-B', '-m', 'research.act_time_mix_20261021.driver',
                'preflight', '--root', str(package_root)]
    env = dict(os.environ, **case['environment_overrides'], PYTHONPATH=str(package_root))
    result = subprocess.run(argv, cwd=package_root, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('Production child preflight failed: ' + result.stderr[-1500:])
    return dict(argv=argv, exit_code=result.returncode, stdout=result.stdout,
                model_boundary='NEXT_IS_REAL_PINNED_CUDA_MODEL_LOAD_NOT_EXECUTED')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True); parser.add_argument('--case-sha', required=True)
    parser.add_argument('--owner', required=True); parser.add_argument('--project-root', required=True)
    parser.add_argument('--package-root', required=True); parser.add_argument('--asset-root', required=True)
    parser.add_argument('--output', required=True)
    a = parser.parse_args()
    print(json.dumps(prepare(a.case, a.case_sha, a.owner, a.package_root, a.asset_root, a.output, a.project_root)))


if __name__ == '__main__':
    main()
