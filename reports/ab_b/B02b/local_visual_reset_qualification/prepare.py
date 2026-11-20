"""Assemble an isolated local renderer candidate from approved source bytes."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent / 'matched_visual_replay_cpu'
sys.path.insert(0, str(REPLAY))
from entry import ORIGINAL, ROOT, TASK, load, proof, read, require, write

sys.path.insert(0, str(TASK))
from replay import _inputs

LOCAL = ROOT / '.runtime/ab_b_local_20261110/local_visual_reset_qualification_001'
NATIVE = ROOT / '.runtime/mx_kaggle_20261025/native_dataset001/packet/native.tar.bin'
SCENE = (ROOT / '.runtime/ab_a_next_20261112/reports/ab_a_next/reset_sources_cloud_001'
         / 'sources/environment')
MESHES = ROOT / '.runtime/act_eval_resume_20261024/inputs002/native/scene/assets'
LOCKS = ROOT / '.runtime/b2_byte_readback083/env'
PYTHON_RELEASE = dict(bytes=34993852, sha256='d0b640eed27fbdd6f5f2bd33444aee53df2c8863f8b2a96f4094717411e3de9c',
                      github_asset_id=586644862,
                      url=('https://github.com/astral-sh/python-build-standalone/releases/download/20260924/'
                           'cpython-3.13.15%2B20260924-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'))
MINIMAL = {'cloudpickle', 'farama-notifications', 'gymnasium', 'opencv-python-headless', 'packaging'}


def pinned_file(path, expected):
    raw = path.read_bytes()
    require(proof(raw) == {key: expected[key] for key in ('bytes', 'sha256')}, 'source bytes differ: ' + path.name)
    return raw


def prepare(proxy):
    spec, _, _ = load()
    require(not LOCAL.exists() and not (ROOT / 'STOP').exists() and not (LOCAL.parent / 'STOP').exists(),
            'existing local renderer preparation or STOP')
    environment = spec['environment']
    manifest_raw = (LOCKS / 'manifest.json').read_bytes()
    require(proof(manifest_raw)['sha256'] == environment['environment_manifest_sha256'],
            'retained Linux environment manifest differs')
    manifest = json.loads(manifest_raw)
    lock_raw = (LOCKS / 'linux_requirements.lock').read_bytes()
    lock_entries = [row for row in manifest['assets'] if row['relative_path'] == 'linux_requirements.lock']
    require(len(lock_entries) == 1 and
            dict(bytes=lock_entries[0]['size_bytes'], sha256=lock_entries[0]['sha256']) == proof(lock_raw),
            'retained Linux requirements differ from original manifest')
    extra = [line for line in lock_raw.decode().splitlines() if line.split('==', 1)[0] in MINIMAL]
    require(len(extra) == len(MINIMAL) and all(re.fullmatch('[a-z0-9-]+==[^ ]+ --hash=sha256:[a-f0-9]{64}', line)
                                              for line in extra), 'missing exact extra dependencies')
    output_scene = LOCAL / 'scene/environment'
    output_wheels = LOCAL / 'wheels'
    output_wheels.mkdir(parents=True)
    for relative, expected in environment['so100_files'].items():
        contained = Path(relative).relative_to('environment')
        source = MESHES / contained.name if contained.suffix == '.stl' else SCENE / contained
        output = output_scene / contained
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(pinned_file(source, expected))
    pinned_file(NATIVE, environment['native_environment'])
    with tarfile.open(NATIVE, 'r:') as archive:
        names = set()
        for member in archive:
            require(member.isfile() and Path(member.name).name == member.name
                    and member.name not in names and member.size < 34 * 1024 ** 2, 'invalid native wheel member')
            names.add(member.name)
            raw = archive.extractfile(member).read()
            (output_wheels / member.name).write_bytes(raw)
    require(proof((output_wheels / 'manifest.json').read_bytes())['sha256']
            == environment['native_environment']['manifest_sha256'], 'native archive manifest differs')
    for row in read(output_wheels / 'manifest.json')['assets']:
        require(Path(row['path']).name == row['path'], 'unexpected native asset path')
        pinned_file(output_wheels / row['path'], row)
    (LOCAL / 'extra_requirements.lock').write_text('\n'.join(extra) + '\n', encoding='utf-8', newline='\n')

    receipt = read(ORIGINAL / 'ARCHIVE_ACCEPTANCE.json')
    remote = 'gdrive:doastra-ab-b-20261110/' + receipt['uploaded']['name']
    env = dict(os.environ, HTTP_PROXY=proxy, HTTPS_PROXY=proxy)
    process = subprocess.run(['rclone', 'cat', '--count', str(spec['source']['archive']['bytes'] + 1),
        '--contimeout', '10s', '--timeout', '30s', '--retries', '1', '--low-level-retries', '1', remote],
        capture_output=True, timeout=65, env=env)
    require(process.returncode == 0, 'bounded source archive read failed')
    _, trajectories = _inputs(spec, process.stdout)
    original = trajectories[0][0][0]
    require(original['kind'] == 'reset' and spec['roots'][0]['root_id'] == 'ncal-r06', 'reset root differs')
    value = dict(status='LOCAL_RENDERER_RESET_PREPARED', source=spec['source']['compute'],
                 parent_replay_contract=spec['contract_id'], archive=proof(process.stdout),
                 scene=environment['so100_files'], native_archive=environment['native_environment'],
                 original_linux_lock=proof(lock_raw), extra_lock=proof((LOCAL/'extra_requirements.lock').read_bytes()),
                 python_release=PYTHON_RELEASE, library_sha256=environment['mujoco_library_sha256'],
                 expected_reset={field: original[field] for field in (
                     'physical_root_sha256', 'integration_sha256', 'observation_sha256', 'step', 'dxy_m', 'yaw_deg')},
                 root_id='ncal-r06', seed=spec['roots'][0]['reset_seed'],
                 limits=dict(resets=1, executed_actions=0, physics_substeps_from_actions=0, neural_calls=0,
                             wall_seconds=60))
    write(LOCAL / 'PREPARED_001.json', value)
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proxy', default='http://127.0.0.1:1089')
    print(json.dumps(prepare(parser.parse_args().proxy)))
