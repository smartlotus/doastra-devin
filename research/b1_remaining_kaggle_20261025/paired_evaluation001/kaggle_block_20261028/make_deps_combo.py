"""Build one CPU kernel that searches a compatible hub/transformers pair.

Keeps safetensors at the packet's 0.6.2 pin, installs candidate
huggingface_hub 0.3x + transformers 4.x into isolated --target dirs, and tests
the packet's model_backend import.  No GPU, no scientific work.
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
KERNEL_ID = 'lotus30/b1-deps-combo-20261028-001'

CODE = r'''
import json, os, subprocess, sys, time
from pathlib import Path

WHEELS = '/kaggle/input/datasets/lotus30/doastra-original-cp313-environment-20261024-v2'
PACKET_TAR = '/kaggle/input/datasets/lotus30/b1-paired-inputs-20261027-g002-bin/INPUT_PACKET.tar.bin'
WORK = Path('/tmp/combo'); WORK.mkdir(parents=True, exist_ok=True)
RESULT = Path('/kaggle/working/B1_DEPS_COMBO.json')

def run(argv, **kw):
    return subprocess.run(argv, capture_output=True, text=True, **kw)

base = run([sys.executable, '-m', 'pip', 'install', '--user', '--no-index',
            '--find-links', WHEELS + '/wheels', '-r', WHEELS + '/linux_requirements.lock'])
mj = run([sys.executable, '-m', 'pip', 'install', '--user', 'mujoco==3.3.7'])
packet = Path('/tmp/packet')
if not (packet / 'PACKET_INDEX.json').is_file():
    extract = run(['tar', '-xf', PACKET_TAR, '-C', str(packet)])
else:
    extract = None

PROBE = r"""
import json
out = {}
try:
    import huggingface_hub as h
    out['hub'] = h.__version__
    out['offline_sym'] = hasattr(h, 'is_offline_mode')
except Exception as exc:
    out['hub_err'] = type(exc).__name__ + ': ' + str(exc)[:120]
try:
    import transformers as t
    out['tf'] = t.__version__
except Exception as exc:
    out['tf_err'] = type(exc).__name__ + ': ' + str(exc)[:160]
try:
    import safetensors
    out['st'] = safetensors.__version__
except Exception as exc:
    out['st_err'] = type(exc).__name__
try:
    from cubeplace_unit import model_backend
    out['model_backend'] = 'OK'
except Exception as exc:
    out['model_backend'] = type(exc).__name__ + ': ' + str(exc)[:200]
print(json.dumps(out, sort_keys=True))
"""

results = []
winner = None
for hub in ('0.34.4', '0.33.4', '0.32.4', '0.31.4'):
    for tf in ('4.57.1', '4.50.3', '4.46.3', '4.44.2'):
        target = WORK / (hub + '_' + tf)
        target.mkdir(exist_ok=True)
        install = run([sys.executable, '-m', 'pip', 'install', '--target', str(target),
                       '--no-deps', 'huggingface_hub==' + hub, 'transformers==' + tf])
        env = dict(os.environ, PYTHONPATH=str(target) + os.pathsep + str(packet / 'deployment'),
                   MUJOCO_GL='disable', PYTHONDONTWRITEBYTECODE='1')
        proc = run([sys.executable, '-B', '-c', PROBE], env=env)
        row = dict(hub=hub, tf=tf, install=install.returncode,
                   out=(proc.stdout or '').strip()[-600:], err=(proc.stderr or '')[-200:])
        results.append(row)
        try:
            payload = json.loads(row['out'])
        except Exception:
            payload = {}
        if payload.get('offline_sym') and payload.get('model_backend') == 'OK':
            winner = row
            break
    if winner:
        break
value = dict(status='DEP_COMBO_WINNER' if winner else 'DEP_COMBO_NO_WINNER',
             base_install=base.returncode, mujoco_install=mj.returncode,
             extract=(extract.returncode if extract else 'already'),
             winner=winner, results=results)
RESULT.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps({k: value[k] for k in ('status', 'winner')}, indent=1))
'''
cells = [dict(id='deps-combo', cell_type='code', metadata={}, execution_count=None,
              outputs=[], source=CODE.splitlines(keepends=True))]
notebook = dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name='python3', display_name='Python 3',
                                              language='python'),
                              language_info=dict(name='python')),
                cells=cells)
(OUT / 'qualification.ipynb').write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
metadata = {'id': KERNEL_ID, 'title': 'B1 Deps Combo 20261028 001',
            'code_file': 'qualification.ipynb', 'language': 'python',
            'kernel_type': 'notebook', 'is_private': True,
            'enable_gpu': False, 'enable_tpu': False, 'enable_internet': True,
            'dataset_sources': ['lotus30/doastra-original-cp313-environment-20261024-v2',
                                'lotus30/b1-paired-inputs-20261027-g002-bin'],
            'competition_sources': [], 'kernel_sources': []}
(OUT / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n', encoding='utf-8')
print(json.dumps({'status': 'DEP_COMBO_KERNEL_BUILT', 'kernel_id': KERNEL_ID}, indent=1))
