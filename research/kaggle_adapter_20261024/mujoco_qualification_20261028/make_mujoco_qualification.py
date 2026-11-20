"""Build one bounded Kaggle GPU MuJoCo/EGL-OSMesa qualification kernel.

Installs MuJoCo from PyPI into /tmp (never /kaggle/working), then renders one
64x64 frame through EGL and, if available, OSMesa.  No project model and no
episode are used.
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
KERNEL_ID = 'lotus30/b1-kaggle-mujoco-qual-20261028-001'

CODE = r'''
import ctypes.util, json, os, subprocess, sys, time
from pathlib import Path

WORK = Path('/tmp/mj_qual')
WORK.mkdir(parents=True, exist_ok=True)
SITE = WORK / 'site'
RESULT = Path('/kaggle/working/B1_MUJOCO_QUALIFICATION.json')
started = time.time()

def note(event, **fields):
    print(json.dumps(dict(event=event, epoch=time.time(), **fields), sort_keys=True), flush=True)

install = subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '--target', str(SITE), 'mujoco'],
    capture_output=True, text=True)
note('pip', returncode=install.returncode, tail=(install.stdout or '')[-400:],
     error=(install.stderr or '')[-600:])
libs = {name: ctypes.util.find_library(name) for name in ('EGL', 'GL', 'OSMesa', 'GLESv2')}
note('libs', **libs)

PROBE = r"""
import json, os
import mujoco
model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><geom type="sphere" size=".1" rgba="1 0 0 1"/></worldbody></mujoco>')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
out = {'version': mujoco.__version__, 'gl': os.environ.get('MUJOCO_GL'), 'forward': True}
if os.environ.get('MUJOCO_GL') != 'disable':
    renderer = mujoco.Renderer(model, 64, 64)
    renderer.update_scene(data)
    pixels = renderer.render()
    renderer.close()
    arr = pixels.astype('float32')
    out.update(shape=list(pixels.shape), min=int(pixels.min()), max=int(pixels.max()),
               std=float(arr.std()), nonuniform=bool(float(arr.std()) > 0.5))
print(json.dumps(out, sort_keys=True))
"""
results = {}
if install.returncode == 0:
    for gl in ('egl', 'osmesa', 'disable'):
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
value = dict(status='MUJOCO_QUALIFICATION_RECORDED', seconds=time.time() - started,
             pip_returncode=install.returncode, libraries=libs, results=results)
egl = results.get('egl', {})
if egl.get('returncode') == 0 and egl.get('payload', {}).get('nonuniform'):
    value['status'] = 'MUJOCO_EGL_RENDER_PASS'
elif egl.get('returncode') == 0:
    value['status'] = 'MUJOCO_EGL_FORWARD_ONLY'
elif results.get('disable', {}).get('returncode') == 0:
    value['status'] = 'MUJOCO_PHYSICS_ONLY_NO_RENDER'
RESULT.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n', encoding='utf-8')
note('done', status=value['status'])
'''
cells = [dict(id='b1-mujoco-qual', cell_type='code', metadata={}, execution_count=None,
              outputs=[], source=CODE.splitlines(keepends=True))]
notebook = dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name='python3', display_name='Python 3',
                                              language='python'),
                              language_info=dict(name='python')),
                cells=cells)
(OUT / 'qualification.ipynb').write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
metadata = {
    'id': KERNEL_ID,
    'title': 'B1 Kaggle Mujoco Qual 20261028 001',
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
print(json.dumps({'status': 'MUJOCO_QUALIFICATION_KERNEL_BUILT', 'out': str(OUT),
                  'kernel_id': KERNEL_ID}, indent=1))
