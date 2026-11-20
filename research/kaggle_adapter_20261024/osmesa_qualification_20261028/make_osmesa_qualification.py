"""Build one bounded Kaggle qualification for the original OSMesa renderer.

The packet's own native_environment.py installs `libosmesa6` via apt-get; this
kernel checks whether the same route works on Kaggle and renders one frame with
MUJOCO_GL=osmesa (falling back to reporting the EGL result already qualified).
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
KERNEL_ID = 'lotus30/b1-kaggle-osmesa-qual-20261028-001'

CODE = r'''
import ctypes.util, json, os, subprocess, sys, time
from pathlib import Path

WORK = Path('/tmp/osmesa_qual')
WORK.mkdir(parents=True, exist_ok=True)
SITE = WORK / 'site'
RESULT = Path('/kaggle/working/B1_OSMESA_QUALIFICATION.json')
started = time.time()

def note(event, **fields):
    print(json.dumps(dict(event=event, epoch=time.time(), **fields), sort_keys=True), flush=True)

apt = subprocess.run(['apt-get', 'update'], capture_output=True, text=True)
note('apt_update', returncode=apt.returncode, tail=(apt.stdout or '')[-300:],
     error=(apt.stderr or '')[-300:])
install = subprocess.run(
    ['apt-get', 'install', '-y', '--no-install-recommends', 'libosmesa6'],
    capture_output=True, text=True)
note('apt_install', returncode=install.returncode, tail=(install.stdout or '')[-400:],
     error=(install.stderr or '')[-400:])
libs = {name: ctypes.util.find_library(name) for name in ('OSMesa', 'EGL', 'GL')}
note('libs', **libs)
pip = subprocess.run([sys.executable, '-m', 'pip', 'install', '--target', str(SITE),
                      'mujoco==3.3.7', 'psutil==7.2.2'],
                     capture_output=True, text=True)
note('pip', returncode=pip.returncode, error=(pip.stderr or '')[-400:])

PROBE = r"""
import json, os
import mujoco
model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size=".1" rgba="1 0 0 1"/></worldbody></mujoco>')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, 128, 128)
renderer.update_scene(data)
pixels = renderer.render()
renderer.close()
arr = pixels.astype('float32')
print(json.dumps({'version': mujoco.__version__, 'gl': os.environ.get('MUJOCO_GL'),
                  'shape': list(pixels.shape), 'min': int(pixels.min()),
                  'max': int(pixels.max()), 'std': float(arr.std()),
                  'nonuniform': bool(float(arr.std()) > 0.5)}, sort_keys=True))
"""
results = {}
if pip.returncode == 0:
    for gl in ('osmesa', 'egl'):
        if gl == 'osmesa' and not libs.get('OSMesa'):
            results[gl] = {'status': 'SKIPPED_NO_LIBOSMESA'}
            continue
        env = dict(os.environ, PYTHONPATH=str(SITE), PYTHONNOUSERSITE='1', MUJOCO_GL=gl)
        run = subprocess.run([sys.executable, '-B', '-c', PROBE],
                             capture_output=True, text=True, env=env)
        payload = None
        for line in reversed((run.stdout or '').strip().splitlines()):
            try:
                payload = json.loads(line)
                break
            except Exception:
                continue
        results[gl] = dict(returncode=run.returncode, payload=payload,
                           stderr=(run.stderr or '')[-400:])
value = dict(status='OSMESA_QUALIFICATION_RECORDED', seconds=time.time() - started,
             apt_update_returncode=apt.returncode, apt_install_returncode=install.returncode,
             pip_returncode=pip.returncode, libraries=libs, results=results)
osmesa = results.get('osmesa', {})
if osmesa.get('returncode') == 0 and osmesa.get('payload', {}).get('nonuniform'):
    value['status'] = 'OSMESA_RENDER_PASS'
elif results.get('egl', {}).get('payload', {}).get('nonuniform'):
    value['status'] = 'OSMESA_UNAVAILABLE_EGL_FALLBACK_PASS'
RESULT.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n', encoding='utf-8')
note('done', status=value['status'])
'''
cells = [dict(id='b1-osmesa-qual', cell_type='code', metadata={}, execution_count=None,
              outputs=[], source=CODE.splitlines(keepends=True))]
notebook = dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name='python3', display_name='Python 3',
                                              language='python'),
                              language_info=dict(name='python')),
                cells=cells)
(OUT / 'qualification.ipynb').write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
metadata = {
    'id': KERNEL_ID,
    'title': 'B1 Kaggle OSMesa Qual 20261028 001',
    'code_file': 'qualification.ipynb',
    'language': 'python',
    'kernel_type': 'notebook',
    'is_private': True,
    'enable_gpu': True,
    'enable_tpu': False,
    'enable_internet': True,
    'dataset_sources': ['lotus30/doastra-original-cp313-environment-20261024-v2'],
    'competition_sources': [],
    'kernel_sources': [],
}
(OUT / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n', encoding='utf-8')
print(json.dumps({'status': 'OSMESA_QUALIFICATION_KERNEL_BUILT', 'out': str(OUT),
                  'kernel_id': KERNEL_ID}, indent=1))
