"""Build one CPU kernel testing hub 1.7.2 + transformers 4.x + tokenizers pins.

Keeps the contract's safetensors 0.6.2, extracts the packet correctly, and
imports the packet's model_backend.  No GPU, no scientific work.
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
KERNEL_ID = 'lotus30/b1-deps-combo2-20261028-001'

CODE = r'''
import json, os, subprocess, sys
from pathlib import Path

WHEELS = '/kaggle/input/datasets/lotus30/doastra-original-cp313-environment-20261024-v2'
PACKET_TAR = '/kaggle/input/datasets/lotus30/b1-paired-inputs-20261027-g002-bin/INPUT_PACKET.tar.bin'
WORK = Path('/tmp/combo2'); WORK.mkdir(parents=True, exist_ok=True)
RESULT = Path('/kaggle/working/B1_DEPS_COMBO2.json')

def run(argv, **kw):
    return subprocess.run(argv, capture_output=True, text=True, **kw)

base = run([sys.executable, '-m', 'pip', 'install', '--user', '--no-index',
            '--find-links', WHEELS + '/wheels', '-r', WHEELS + '/linux_requirements.lock'])
packet = Path('/tmp/packet'); packet.mkdir(parents=True, exist_ok=True)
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
    import tokenizers
    out['tok'] = tokenizers.__version__
except Exception as exc:
    out['tok_err'] = type(exc).__name__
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

combos = [
    ('1.7.2', '4.57.1', '0.22.1'),
    ('1.7.2', '4.50.3', '0.21.4'),
    ('1.7.2', '4.46.3', '0.20.3'),
]
results = []
winner = None
for hub, tf, tok in combos:
    target = WORK / (hub + '_' + tf + '_' + tok)
    target.mkdir(exist_ok=True)
    install = run([sys.executable, '-m', 'pip', 'install', '--target', str(target),
                   '--no-deps', 'huggingface_hub==' + hub, 'transformers==' + tf,
                   'tokenizers==' + tok])
    env = dict(os.environ, PYTHONPATH=str(target) + os.pathsep + str(packet / 'deployment'),
               MUJOCO_GL='disable', PYTHONDONTWRITEBYTECODE='1')
    proc = run([sys.executable, '-B', '-c', PROBE], env=env)
    row = dict(hub=hub, tf=tf, tok=tok, install=install.returncode,
               out=(proc.stdout or '').strip()[-700:], err=(proc.stderr or '')[-200:])
    results.append(row)
    try:
        payload = json.loads(row['out'])
    except Exception:
        payload = {}
    if payload.get('offline_sym') and payload.get('model_backend') == 'OK' and payload.get('st') == '0.6.2':
        winner = row
        break
value = dict(status='DEP_COMBO2_WINNER' if winner else 'DEP_COMBO2_NO_WINNER',
             base_install=base.returncode, extract=(extract.returncode if extract else 'already'),
             winner=winner, results=results)
RESULT.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps({k: value[k] for k in ('status', 'winner')}, indent=1))
'''
cells = [dict(id='deps-combo2', cell_type='code', metadata={}, execution_count=None,
              outputs=[], source=CODE.splitlines(keepends=True))]
notebook = dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name='python3', display_name='Python 3',
                                              language='python'),
                              language_info=dict(name='python')),
                cells=cells)
(OUT / 'qualification.ipynb').write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
metadata = {'id': KERNEL_ID, 'title': 'B1 Deps Combo2 20261028 001',
            'code_file': 'qualification.ipynb', 'language': 'python',
            'kernel_type': 'notebook', 'is_private': True,
            'enable_gpu': False, 'enable_tpu': False, 'enable_internet': True,
            'dataset_sources': ['lotus30/doastra-original-cp313-environment-20261024-v2',
                                'lotus30/b1-paired-inputs-20261027-g002-bin'],
            'competition_sources': [], 'kernel_sources': []}
(OUT / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n', encoding='utf-8')
print(json.dumps({'status': 'DEP_COMBO2_KERNEL_BUILT', 'kernel_id': KERNEL_ID}, indent=1))
