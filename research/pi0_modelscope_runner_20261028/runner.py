"""Offline binding and Linux-only finite Pi0 AMD qualification controller."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from state import read, write, sha, space

HERE = Path(__file__).resolve().parent
MANIFEST = 'b20b551eadb3f385c5a3a00e83deec553a913a8ce64a2cd8b4f1fb2fb0ed4304'
BASE = '8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303'
STATS = '0745c569c973e2bff5335c6a67f13658190d1ca90e5c008e6f65b59fc0183fad'
SOURCE_LOCK_SHA = '6f604e5bdd623bf7da0ede099b2e4ac7a96ae5defe142b89b6c728c2dd523f99'


def validate_source_lock(project, assets):
    canonical = Path(project)/'plans/pi0_min_train_20261021/ENVIRONMENT_SOURCE_LOCK.json'
    supplied = Path(assets)/'ENVIRONMENT_SOURCE_LOCK.json'
    if sha(canonical) != SOURCE_LOCK_SHA or sha(supplied) != SOURCE_LOCK_SHA:
        raise ValueError('Canonical historical source lock byte identity differs')


def bind(a):
    project, assets, data, env = [p.resolve() for p in (a.project, a.assets, a.data, a.environment)]
    space(a.output.parent)
    validate_source_lock(project, assets)
    if read(env/'RESULT.json')['status'] != 'SMALL_TENSOR_PASS_NOT_PI0':
        raise ValueError('Actual small HIP qualification required')
    if sha(data/'manifest.json') != MANIFEST or sha(assets/'base/model.safetensors') != BASE:
        raise ValueError('Official Base/common96 local bytes differ')
    sources = {}
    for directory in ('research/pi0_min_train_20261021', 'research/pusht_act_pool_20261021/portable_unit'):
        for path in (project/directory).rglob('*.py'):
            sources[path.relative_to(project).as_posix()] = sha(path)
    if not sources:
        raise ValueError('No project source')
    files = {str(env/name): sha(env/name) for name in ('RESULT.json', 'tensor_result.json', 'pip_freeze.stdout', 'pip_check.stdout')}
    for name in ('ASSET_REVISIONS.json', 'ENVIRONMENT_SOURCE_LOCK.json', 'TOKENIZER_FILES.json', 'base/config.json'):
        files[str(assets/name)] = sha(assets/name)
    write(a.output, dict(schema='pi0.amd.qualification.binding.v1', project=str(project), assets=str(assets),
        data=str(data), environment=str(env), sources=sources, files=files,
        runner_sources={p.name: sha(p) for p in HERE.glob('*.py')},
        base_sha256=BASE, data_manifest_sha256=MANIFEST, stats_sha256=STATS,
        scope='QUALIFICATION_ONLY_NO_FORMAL_ENDPOINT', updates=a.updates, wall_seconds=a.wall_seconds,
        actual_update_cap=a.updates+1, replay_rtol=1e-5, replay_atol=1e-6))


def validate_binding(b):
    if b['schema'] != 'pi0.amd.qualification.binding.v1' or b['scope'] != 'QUALIFICATION_ONLY_NO_FORMAL_ENDPOINT':
        raise ValueError('Qualification binding required')
    if not 10 <= b['updates'] <= 20 or not 60 <= b['wall_seconds'] <= 7200 or b['actual_update_cap'] != b['updates']+1:
        raise ValueError('Finite 10..20 update / <=2h scope required')
    if (b['base_sha256'], b['data_manifest_sha256'], b['stats_sha256']) != (BASE, MANIFEST, STATS):
        raise ValueError('Scientific asset identity differs')
    if (b['replay_rtol'], b['replay_atol']) != (1e-5, 1e-6):
        raise ValueError('Frozen replay tolerance differs')
    project = Path(b['project']).resolve()
    validate_source_lock(project, b['assets'])
    for name, expected in b['sources'].items():
        path = (project/name).resolve(); path.relative_to(project)
        if sha(path) != expected:
            raise ValueError('Source changed: '+name)
    for name, expected in b['files'].items():
        if sha(name) != expected:
            raise ValueError('Asset/environment changed: '+name)
    for name, expected in b['runner_sources'].items():
        if sha(HERE/name) != expected:
            raise ValueError('Runner changed: '+name)


def effective_deadline(now, session_start, overall_deadline, budget):
    import math
    if not all(math.isfinite(x) for x in (now,session_start,overall_deadline,budget)):
        raise ValueError('Finite timing values required')
    if session_start > now or not 0 < overall_deadline-session_start <= 7200:
        raise ValueError('Original session start and <=7200s overall deadline required')
    deadline = min(now+budget, overall_deadline-1200)
    if deadline-now < 120:
        raise ValueError('Insufficient remaining budget after 1200s closeout reserve')
    return deadline


def execute(a):
    if sys.platform != 'linux':
        raise RuntimeError('Linux only; no model import performed')
    started = time.time()
    binding = a.binding.resolve(); b = read(binding); validate_binding(b)
    deadline = effective_deadline(started, a.session_start_epoch, a.overall_deadline_epoch, b['wall_seconds'])
    root = a.run.resolve()
    if root.exists():
        raise FileExistsError('Fresh run required; no automatic replay/resume')
    space(root.parent, 12*1024**3)  # two reference checkpoints + final/pause + scratch
    root.mkdir()
    write(root/'BINDING.json', b)
    write(root/'OPENED.json', dict(epoch=started, deadline_epoch=deadline,
          session_start_epoch=a.session_start_epoch, overall_deadline_epoch=a.overall_deadline_epoch,
          closeout_reserve_seconds=1200, binding_sha256=sha(root/'BINDING.json')))
    phases = []
    for phase in ('reference', 'replay'):
        if (root/'STOP').exists():
            break
        remaining = deadline-time.time()
        if remaining <= 0:
            break
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   PYTHONPATH=b['project'], TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        with (root/(phase+'.stdout')).open('xb') as out, (root/(phase+'.stderr')).open('xb') as err:
            p = subprocess.Popen([sys.executable, '-B', str(HERE/'worker.py'), str(root), phase],
                                 cwd=root, env=env, stdout=out, stderr=err, start_new_session=True)
            timeout = False
            try:
                p.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timeout = True; os.killpg(p.pid, signal.SIGKILL); p.wait(timeout=15)
        phases.append(dict(phase=phase, returncode=p.returncode, timeout=timeout))
        if p.returncode or timeout:
            break
    passed = len(phases)==2 and all(p['returncode']==0 and not p['timeout'] for p in phases) and (root/'QUALIFIED.json').is_file()
    write(root/'RESULT.json', dict(status='AMD_PI0_QUALIFICATION_PASS_NOT_FORMAL' if passed else 'STOPPED_OR_FAILED_NO_AUTOMATIC_REPLAY',
          phases=phases, elapsed_seconds=time.time()-started, formal_updates=0, formal_episodes=0,
          actual_update_cap=b['actual_update_cap'], checkpoint_storage='LOCAL_ONLY_PROVIDER_RETRIEVAL_NOT_VERIFIED'))
    return 0 if passed else 1


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='mode', required=True)
    q = sub.add_parser('bind')
    for name in ('project', 'assets', 'data', 'environment', 'output'):
        q.add_argument('--'+name, type=Path, required=True)
    q.add_argument('--updates', type=int, choices=range(10,21), default=10)
    q.add_argument('--wall-seconds', type=int, required=True, help='Explicit maximum remaining worker budget, not an additional session budget')
    q = sub.add_parser('run'); q.add_argument('--binding', type=Path, required=True); q.add_argument('--run', type=Path, required=True)
    q.add_argument('--session-start-epoch', type=float, required=True)
    q.add_argument('--overall-deadline-epoch', type=float, required=True)
    a = p.parse_args()
    if a.mode=='bind':
        if not 60 <= a.wall_seconds <= 7200: p.error('wall seconds must be 60..7200')
        bind(a); return 0
    return execute(a)


if __name__ == '__main__':
    sys.exit(main())
