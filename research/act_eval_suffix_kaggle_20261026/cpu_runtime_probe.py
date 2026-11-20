"""CPU-only original Python package extraction and standard-library readback.

No provider API, credentials, third-party Python imports or scientific execution.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

EXPECTED = '3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'
CHANGES_SHA = '3c424cff843105e1524ebc10be22ce5daa859ec4683dc369b1f6bb108dfaf963'
NAMES = ('python3.13', 'libpython3.13', 'libpython3.13-stdlib', 'python3.13-venv')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, env=None):
    result = subprocess.run(args, capture_output=True, text=True, timeout=60, env=env)
    return dict(argv=args, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)


def main(assets, output):
    assets, output = Path(assets).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='NOT_VALIDATED', model_calls=0, native_simulation_calls=0,
                  gpu_calls=0, qualification_calls=0, python_host=sys.version,
                  platform=platform.platform(), libc=platform.libc_ver(),
                  os_release=Path('/etc/os-release').read_text(), steps=[])
    try:
        if sys.platform != 'linux' or platform.machine() != 'x86_64':
            raise RuntimeError('Linux x86_64 required')
        changes = assets / 'python3.13_amd64.changes'
        if sha(changes) != CHANGES_SHA:
            raise ValueError('Original checksum manifest mismatch')
        rows = {}
        text = changes.read_text().split('Checksums-Sha256:\n', 1)[1]
        for line in text.splitlines():
            if not line.startswith(' '):
                break
            digest, size, name = line.split()
            rows[name] = (digest, int(size))
        target = output / 'runtime'
        target.mkdir()
        for name in NAMES:
            filename = name + '_3.13.16-1+noble1_amd64.deb'
            package = assets / 'packages' / filename
            if (sha(package), package.stat().st_size) != rows[filename]:
                raise ValueError('Original package mismatch: ' + filename)
            step = run(['dpkg-deb', '--extract', str(package), str(target)])
            report['steps'].append(step)
            if step['returncode']:
                raise RuntimeError('DEB extraction failed')
        python = str(target / 'usr/bin/python3.13')
        env = dict(os.environ, PYTHONHOME=str(target / 'usr'),
                   LD_LIBRARY_PATH=str(target / 'usr/lib/x86_64-linux-gnu'),
                   PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        report['binary_sha256'] = sha(Path(python))
        for command in [['getconf', 'GNU_LIBC_VERSION'], ['ldd', python]]:
            report['steps'].append(run(command, env))
        code = ('import sys,json,sysconfig,ssl,sqlite3,lzma,bz2,ctypes,venv;'
                'print(json.dumps(dict(python=sys.version,soabi=sysconfig.get_config_var("SOABI"),'
                'ssl=ssl.OPENSSL_VERSION,scientific_calls=0)))')
        step = run([python, '-B', '-s', '-c', code], env)
        report['steps'].append(step)
        if step['returncode']:
            raise RuntimeError('Recovered interpreter/stdlib failed; inspect OS and ldd evidence')
        report['identity'] = json.loads(step['stdout'])
        if report['identity']['python'] != EXPECTED:
            raise RuntimeError('Exact original version mismatch')
        report['status'] = 'CPU_INTERPRETER_STDLIB_PASS_NOT_SCIENTIFIC_ADMISSION'
    except Exception as exc:
        report['error'] = type(exc).__name__ + ': ' + str(exc)
    (output / 'CPU_RUNTIME_READBACK.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['status'].startswith('CPU_INTERPRETER_STDLIB_PASS') else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    raise SystemExit(main(args.assets, args.output))
