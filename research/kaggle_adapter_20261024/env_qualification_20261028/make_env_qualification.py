"""Build one bounded Kaggle GPU environment qualification kernel.

It rebuilds the pinned CPython 3.13 environment from the mounted wheel dataset
and checks CUDA/version/native libraries.  It runs no model and no episode.
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
KERNEL_ID = 'lotus30/b1-kaggle-env-qual-20261028-001'
WHEELS = '/kaggle/input/datasets/lotus30/doastra-original-cp313-environment-20261024-v2'

CODE = r'''
import json, os, subprocess, sys, time
from pathlib import Path

WHEELS = '__WHEELS__'
WORK = Path('/kaggle/working/env_qual')
WORK.mkdir(parents=True, exist_ok=True)
RESULT = Path('/kaggle/working/B1_ENV_QUALIFICATION.json')
SITE = WORK / 'site'

def note(event, **fields):
    row = dict(event=event, epoch=time.time(), **fields)
    print(json.dumps(row, sort_keys=True), flush=True)

def write(value):
    RESULT.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n', encoding='utf-8')

started = time.time()
note('start', python=sys.version)
try:
    install = subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '--no-index',
         '--find-links', str(Path(WHEELS) / 'wheels'),
         '--target', str(SITE), '--upgrade',
         '-r', str(Path(WHEELS) / 'linux_requirements.lock')],
        check=False, capture_output=True, text=True)
    note('pip_finished', returncode=install.returncode,
         tail=(install.stdout or '')[-800:], error=(install.stderr or '')[-800:])
    if install.returncode != 0:
        write(dict(status='ENV_INSTALL_FAILED', returncode=install.returncode,
                   stderr_tail=(install.stderr or '')[-2000:], seconds=time.time() - started))
        raise SystemExit(0)
    probe = Path(sys.executable)
    script = r"""
import ctypes.util, importlib.metadata as meta, importlib.util, json, platform, sys
checks = {}
versions = {}
for name in ('torch', 'torchvision', 'lerobot'):
    try:
        versions[name] = meta.version(name)
    except Exception as exc:
        versions[name] = 'MISSING:' + type(exc).__name__
checks['python_313'] = sys.version_info[:2] == (3, 13)
checks['torch_2_10'] = versions.get('torch', '').startswith('2.10.0')
checks['torchvision_0_25'] = versions.get('torchvision', '').startswith('0.25.0')
checks['lerobot_0_4_4'] = versions.get('lerobot', '').startswith('0.4.4')
try:
    import torch
    checks['cuda_available'] = bool(torch.cuda.is_available())
    checks['cuda_build'] = torch.version.cuda
    if torch.cuda.is_available():
        checks['device'] = torch.cuda.get_device_name(0)
        value = float(torch.arange(16, device='cuda', dtype=torch.float32).sum().cpu())
        checks['cuda_sum_120'] = value == 120.0
        checks['cuda_sum_value'] = value
    else:
        checks['cuda_sum_120'] = False
except Exception as exc:
    checks['torch_import_error'] = type(exc).__name__ + ': ' + str(exc)[:200]
checks['mujoco_spec'] = importlib.util.find_spec('mujoco') is not None
checks['osmesa_library'] = ctypes.util.find_library('OSMesa')
checks['platform'] = platform.platform()
checks['python'] = platform.python_version()
print(json.dumps(dict(versions=versions, checks=checks), sort_keys=True))
"""
    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONPATH=str(SITE))
    run = subprocess.run([str(probe), '-B', '-c', script], capture_output=True, text=True, env=env)
    note('probe_finished', returncode=run.returncode)
    payload = None
    for line in reversed((run.stdout or '').strip().splitlines()):
        try:
            payload = json.loads(line)
            break
        except Exception:
            continue
    value = dict(status='ENV_QUALIFICATION_RECORDED', seconds=time.time() - started,
                 pip_returncode=install.returncode, probe_returncode=run.returncode,
                 probe_stdout_tail=(run.stdout or '')[-2000:],
                 probe_stderr_tail=(run.stderr or '')[-2000:],
                 payload=payload)
    if payload:
        checks = payload['checks']
        required = ('python_313', 'torch_2_10', 'torchvision_0_25', 'lerobot_0_4_4',
                    'cuda_available', 'cuda_sum_120')
        value['status'] = ('NATIVE_QUALIFICATION_PASS'
                           if all(checks.get(k) is True for k in required)
                           else 'NATIVE_QUALIFICATION_INCOMPLETE')
        value['required_checks'] = {k: checks.get(k) for k in required}
        value['osmesa'] = checks.get('osmesa_library')
        value['mujoco'] = checks.get('mujoco_spec')
    write(value)
    note('done', status=value['status'])
except Exception as exc:
    write(dict(status='ENV_QUALIFICATION_EXCEPTION', error_type=type(exc).__name__,
               error=str(exc)[:400], seconds=time.time() - started))
    raise
'''
CODE = CODE.replace('__WHEELS__', WHEELS)
cells = [dict(id='b1-env-qual', cell_type='code', metadata={}, execution_count=None,
              outputs=[], source=CODE.splitlines(keepends=True))]
notebook = dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name='python3', display_name='Python 3',
                                              language='python'),
                              language_info=dict(name='python')),
                cells=cells)
(OUT / 'qualification.ipynb').write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
metadata = {
    'id': KERNEL_ID,
    'title': 'B1 Kaggle Env Qual 20261028 001',
    'code_file': 'qualification.ipynb',
    'language': 'python',
    'kernel_type': 'notebook',
    'is_private': True,
    'enable_gpu': True,
    'enable_tpu': False,
    'enable_internet': False,
    'dataset_sources': ['lotus30/doastra-original-cp313-environment-20261024-v2'],
    'competition_sources': [],
    'kernel_sources': [],
}
(OUT / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n', encoding='utf-8')
print(json.dumps({'status': 'ENV_QUALIFICATION_KERNEL_BUILT', 'out': str(OUT),
                  'kernel_id': KERNEL_ID, 'gpu': True, 'internet': False}, indent=1))
