"""Build one CPU kernel testing a .pth-based huggingface_hub shim.

sitecustomize was not imported in the Kaggle child (marker=false).  .pth files
are processed by site for every site directory, so test whether a user-site
.pth + module reliably injects is_offline_mode for hub 0.34.4 while keeping
transformers 4.57.1 and safetensors 0.6.2.
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
KERNEL_ID = 'lotus30/b1-deps-combo4-20261028-001'

CODE = r'''
import json, os, site, subprocess, sys
from pathlib import Path

WHEELS = '/kaggle/input/datasets/lotus30/doastra-original-cp313-environment-20261024-v2'
PACKET_TAR = '/kaggle/input/datasets/lotus30/b1-paired-inputs-20261027-g002-bin/INPUT_PACKET.tar.bin'
WORK = Path('/tmp/combo4'); WORK.mkdir(parents=True, exist_ok=True)
RESULT = Path('/kaggle/working/B1_DEPS_COMBO4.json')

def run(argv, **kw):
    return subprocess.run(argv, capture_output=True, text=True, **kw)

base = run([sys.executable, '-m', 'pip', 'install', '--user', '--no-index',
            '--find-links', WHEELS + '/wheels', '-r', WHEELS + '/linux_requirements.lock'])
packet = Path('/tmp/packet'); packet.mkdir(parents=True, exist_ok=True)
if not (packet / 'PACKET_INDEX.json').is_file():
    extract = run(['tar', '-xf', PACKET_TAR, '-C', str(packet)])
else:
    extract = None
target = WORK / 'tf4'
target.mkdir(exist_ok=True)
install = run([sys.executable, '-m', 'pip', 'install', '--target', str(target),
               '--no-deps', 'huggingface_hub==0.34.4', 'transformers==4.57.1',
               'tokenizers==0.22.1'])
user_site = Path(site.getusersitepackages()); user_site.mkdir(parents=True, exist_ok=True)
marker = user_site / 'pth_shim.marker'
if marker.exists():
    marker.unlink()
(user_site / 'b1_hub_shim.py').write_text(
    'from pathlib import Path as _P\n'
    'try:\n'
    '    _P(' + repr(str(marker)) + ').write_text("loaded")\n'
    'except Exception:\n'
    '    pass\n'
    'try:\n'
    '    import huggingface_hub as _hub\n'
    '    if not hasattr(_hub, "is_offline_mode"):\n'
    '        _hub.is_offline_mode = lambda: False\n'
    'except Exception:\n'
    '    pass\n', encoding='utf-8')
(user_site / 'zz_b1_hub_shim.pth').write_text('import b1_hub_shim\n', encoding='utf-8')

PROBE = r"""
import json
from pathlib import Path
out = {'marker': Path(r'MARKER').is_file(), 'user_site_enabled': __import__('site').ENABLE_USER_SITE,
       'no_user_site': __import__('sys').flags.no_user_site}
try:
    import huggingface_hub as h
    out['hub'] = h.__version__
    out['offline_sym'] = hasattr(h, 'is_offline_mode')
    try:
        from huggingface_hub import is_offline_mode
        out['offline_import'] = True
    except Exception as exc:
        out['offline_import'] = type(exc).__name__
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
""".replace('MARKER', str(marker))
env = dict(os.environ, PYTHONPATH=str(target) + os.pathsep + str(packet / 'deployment'),
           MUJOCO_GL='disable', PYTHONDONTWRITEBYTECODE='1')
proc = run([sys.executable, '-B', '-c', PROBE], env=env)
value = dict(status='DEP_COMBO4_RECORDED', base_install=base.returncode,
             install=install.returncode, extract=(extract.returncode if extract else 'already'),
             user_site=str(user_site), marker_exists=marker.exists(),
             stdout=(proc.stdout or '').strip()[-900:], stderr=(proc.stderr or '')[-300:])
RESULT.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps(value, indent=1))
'''
cells = [dict(id='deps-combo4', cell_type='code', metadata={}, execution_count=None,
              outputs=[], source=CODE.splitlines(keepends=True))]
notebook = dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name='python3', display_name='Python 3',
                                              language='python'),
                              language_info=dict(name='python')),
                cells=cells)
(OUT / 'qualification.ipynb').write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
metadata = {'id': KERNEL_ID, 'title': 'B1 Deps Combo4 20261028 001',
            'code_file': 'qualification.ipynb', 'language': 'python',
            'kernel_type': 'notebook', 'is_private': True,
            'enable_gpu': False, 'enable_tpu': False, 'enable_internet': True,
            'dataset_sources': ['lotus30/doastra-original-cp313-environment-20261024-v2',
                                'lotus30/b1-paired-inputs-20261027-g002-bin'],
            'competition_sources': [], 'kernel_sources': []}
(OUT / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n', encoding='utf-8')
print(json.dumps({'status': 'DEP_COMBO4_KERNEL_BUILT', 'kernel_id': KERNEL_ID}, indent=1))
