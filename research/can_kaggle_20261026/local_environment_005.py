"""Read-only local Can platform/library comparison; no restore or native import."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from runtime_environment import clean_can_environment

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/can_kaggle_20261026'
ORIGINAL = ROOT / 'reports/branch3_can_r2_20261020'

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    if sys.platform != 'linux':
        raise RuntimeError('Use existing Ubuntu-24.04 WSL; no installation')
    integration = ROOT / '.runtime/act_eval_suffix_kaggle_20261026/integration001'
    runtime = integration / 'runtime'
    python = integration / 'bootstrap_venv/bin/python'
    library_file = ORIGINAL / 'c1_recovery_v3/received/run/OSMESA_STATIC.json'
    wheel_file = library_file.with_name('WHEEL_LOCK.json')
    contract_file = ORIGINAL / 'can_min_path_diag_v4/CPU_PREPARATION_CONTRACT.json'
    contract = json.loads(contract_file.read_text())
    lock = json.loads(wheel_file.read_text())
    env = clean_can_environment(runtime, Path(__file__).parent, os.environ)
    code = 'import sys,platform,sysconfig,json;print(json.dumps(dict(version=sys.version,executable=sys.executable,prefix=sys.prefix,base_prefix=sys.base_prefix,machine=platform.machine(),libc=platform.libc_ver(),soabi=sysconfig.get_config_var("SOABI"))))'
    probe = subprocess.run([str(python), '-B', '-c', code], env=env,
                           capture_output=True, text=True, timeout=30)
    libraries = []
    for name, expected in json.loads(library_file.read_text())['files'].items():
        path = Path(name)
        actual = dict(bytes=path.stat().st_size, sha256=sha(path)) if path.is_file() else None
        libraries.append(dict(path=name, expected=expected, actual=actual,
                              status='MATCH' if actual == expected else 'MISSING' if actual is None else 'DIFFERENT'))
    # Filename-derived tags only: the absent wheel ZIP bytes are not qualified.
    wheels = [dict(filename=row['filename'], bytes=row['bytes'], sha256=row['sha256']) for row in lock['wheels']]
    binding = next(value['environment'] for value in contract.values()
                   if isinstance(value, dict) and isinstance(value.get('environment'), dict)
                   and value['environment'].get('bytes') == 365117440)
    result = dict(status='LOCAL_STATIC_COMPARISON_ARCHIVE_MISSING_NO_RESTORE',
        probe=dict(returncode=probe.returncode, stdout=probe.stdout, stderr=probe.stderr),
        libraries=libraries, original_wheels=wheels, installed_source_files=contract['installed_source_files'],
        controlled_get=binding, required_archive_bytes=365117440,
        required_archive_sha256='db1accf72b29bcec5a89008f8d3edd48170f17a1b479070d34664e05400b9db2',
        inputs={str(p.relative_to(ROOT)):sha(p) for p in (library_file,wheel_file,contract_file,integration/'INTEGRATION.json',Path(__file__))},
        native_calls=0,model_calls=0,qualification_updates=0,installation_calls=0,
        note='Library bytes read only; no dlopen, ldd, simulator, pip or environment restoration. Host comparison is WSL, not Kaggle.')
    with (REPORT/'LOCAL_ENVIRONMENT_005.json').open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=result['status'],python_returncode=probe.returncode,
                          libraries={s:sum(r['status']==s for r in libraries) for s in ('MATCH','MISSING','DIFFERENT')})))

if __name__ == '__main__':
    main()
