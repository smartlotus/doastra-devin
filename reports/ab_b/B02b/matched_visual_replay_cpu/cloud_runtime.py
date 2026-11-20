"""Kaggle-side environment, archive and renderer binding for the finite replay."""
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def file_proof(path):
    with path.open('rb') as stream:
        return dict(bytes=path.stat().st_size, sha256=file_digest(stream, 'sha256').hexdigest())


def require(condition, error):
    if not condition:
        raise ValueError(error)


def write(path, data, cap):
    encoded = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
    require(len(encoded) <= cap, 'compact result exceeds frozen cap')
    temporary = path.with_suffix('.pending')
    with temporary.open('xb') as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    require(not path.exists(), 'result already committed')
    temporary.rename(path)


def child(spec, scene, archive, output, ledger, deadline):
    import mujoco
    from ab_b.replay import replay
    sys.path.insert(0, str(scene / 'environment/src'))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    require(mujoco.__version__ == '3.3.7', 'original MuJoCo version differs')
    library = Path(mujoco.__file__).parent / 'libmujoco.so.3.3.7'
    require(file_proof(library)['sha256'] == spec['environment']['mujoco_library_sha256'],
            'original MuJoCo shared library differs')
    require(os.environ.get('MUJOCO_GL') == 'egl', 'required EGL backend differs')
    require(time.monotonic() < deadline, 'no time left for native construction')
    environment = PushT(scene / 'environment/model/human_env.xml', max_steps=1000)
    try:
        from OpenGL import GL
        renderer = {name: GL.glGetString(token).decode() for name, token in (
            ('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION))}
        require(spec['environment']['render_vendor'] in renderer['vendor'], 'required Mesa renderer differs')
        value = replay(environment, mujoco, spec, archive.read_bytes(), pose_match=check_xy_pose_match,
                       should_stop=lambda: Path('/kaggle/working/STOP').exists(), deadline=deadline,
                       ledger_path=ledger)
        value['renderer'] = renderer
        value['mujoco_library_sha256'] = spec['environment']['mujoco_library_sha256']
        require('torch' not in sys.modules, 'replay imported a model framework')
        write(output, value, spec['artifact_cap_bytes'])
    finally:
        environment.close()


def notebook_main(spec, sources):
    working = Path('/kaggle/working')
    finished = working / 'MATCHED_VISUAL_REPLAY.json'
    started = time.monotonic()
    deadline = started + spec['active_seconds']
    exit_reason = None
    result = None
    ledger_snapshot = None
    safety_limit = 'no worker invocation'
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('active replay deadline')))
    signal.alarm(spec['active_seconds'] + 10)
    try:
        require(datetime.now(timezone.utc) < datetime.fromisoformat(spec['latest_start_utc']), 'provider start window expired')
        require(not finished.exists() and not (working / 'STOP').exists(), 'existing compact output or STOP')
        require(not Path('/dev/nvidia0').exists(), 'provider attached a GPU')
        payload = {key: value for key, value in spec.items() if key != 'contract_id'}
        require(sha256(canonical(payload)).hexdigest() == spec['contract_id'], 'replay contract differs')
        require({name: sha256(text.encode()).hexdigest() for name, text in sources.items()} == spec['sources_sha256'],
                'runtime source bundle differs')
        archive_proof = spec['source']['archive']
        matching = [path for path in Path('/kaggle/input').rglob(archive_proof['name'])
                    if path.is_file() and path.stat().st_size == archive_proof['bytes']
                    and file_proof(path)['sha256'] == archive_proof['sha256']]
        require(len(matching) == 1, 'accepted original archive not uniquely mounted')
        with tempfile.TemporaryDirectory(prefix='matched-visual-replay-', dir=working) as folder:
            scratch = Path(folder)
            for name, code in sources.items():
                destination = scratch / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(code, encoding='utf-8', newline='\n')
            sys.path.insert(0, str(scratch))
            from a02_cloud_runtime import setup
            python, env, scene, _, _ = setup(spec['environment'], scratch)
            for relative, pin in spec['environment']['so100_files'].items():
                require(file_proof(scene / relative) == pin, 'native scene member differs')
            icd = scratch / 'mesa_egl.json'
            write(icd, dict(file_format_version='1.0.0', ICD=dict(
                library_path='/usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0')), 4096)
            env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(icd)
            require(time.monotonic() < deadline, 'setup exhausted active budget')
            spec_path = scratch / 'contract.json'
            spec_path.write_bytes(canonical(spec))
            result_path = scratch / 'worker-result.json'
            ledger_path = scratch / 'worker-ledger.json'
            code = ('import runpy,sys;sys.path.insert(0,sys.argv.pop(1));'
                    'runpy.run_module("cloud_runtime",run_name="__main__")')
            command = [str(python), '-I', '-B', '-c', code, str(scratch), str(spec_path), str(scene),
                       str(matching[0]), str(result_path), str(ledger_path), str(deadline)]
            safety_limit = 'worker invoked with frozen caps'
            try:
                subprocess.run(command, check=True, env=env, timeout=max(.1, deadline - time.monotonic()))
            finally:
                if ledger_path.is_file() and ledger_path.stat().st_size <= spec['artifact_cap_bytes']:
                    ledger_snapshot = json.loads(ledger_path.read_bytes())
                if result_path.is_file() and result_path.stat().st_size <= spec['artifact_cap_bytes']:
                    result = json.loads(result_path.read_bytes())
    except Exception as error:
        exit_reason = dict(type=type(error).__name__)
        if isinstance(error, (ValueError, TimeoutError)):
            exit_reason['detail'] = str(error)[:300]
    finally:
        signal.alarm(0)
    answer = dict(contract_id=spec['contract_id'], source=spec['source']['compute'], status=(
        'WORKER_RESULT' if exit_reason is None and result is not None else 'EXECUTION_INCOMPLETE'),
        worker=result, ledger=ledger_snapshot, failure=exit_reason, active_seconds=time.monotonic() - started,
        work_bound=safety_limit, planned_caps=spec['limits'], automatic_replay=False)
    write(finished, answer, spec['artifact_cap_bytes'])
    print(json.dumps(dict(status=answer['status'], active_seconds=answer['active_seconds'])), flush=True)


if __name__ == '__main__':
    spec_path, scene, archive, output, ledger = map(Path, sys.argv[1:6])
    child(json.loads(spec_path.read_bytes()), scene, archive, output, ledger, float(sys.argv[6]))
