"""Original pinned native setup and narrow CPU historical-observation worker."""
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tarfile
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def proof(path):
    with path.open('rb') as stream:
        return dict(bytes=path.stat().st_size, sha256=file_digest(stream, 'sha256').hexdigest())


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def child(spec, scene, archive, output, deadline):
    import mujoco as mj
    import numpy as np
    sys.path.insert(0, str(scene / 'environment/src'))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match
    from ab_b.recovery_replay import run
    require(mj.__version__ == '3.3.7' and np.__version__ == '2.2.6', 'original native package version differs')
    library = Path(mj.__file__).parent / 'libmujoco.so.3.3.7'
    require(proof(library)['sha256'] == spec['environment']['mujoco_library_sha256'], 'original MuJoCo library changed')
    def guard():
        require(time.monotonic() < deadline, 'recovery active deadline reached')
        require(not any(p.exists() for p in (Path('/kaggle/working/STOP'), output/'STOP.json')),
                'scoped STOP before next native operation')
    guard()
    env = PushT(scene / 'environment/model/human_env.xml', max_steps=1000)
    try:
        env.renderer._gl_context.make_current()
        from OpenGL import GL
        renderer = {name: GL.glGetString(flag).decode() for name, flag in
                    (('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION))}
        require(spec['environment']['render_vendor'] in renderer['vendor'], 'original Mesa renderer vendor differs')
        value = run(spec, archive.read_bytes(), output, env, mj, check_xy_pose_match, guard)
        native = dict(contract_id=spec['contract_id'], renderer=renderer, mujoco_library=proof(library), python=sys.version,
                     numpy_version=np.__version__, peak_child_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     model_instances=0, teacher_queries=0, policy_queries=0, optimizer_updates=0)
        write(output/'NATIVE_RUNTIME.json', native)
    finally:
        env.close()


def notebook_main(spec, sources):
    working = Path('/kaggle/working')
    require(Path.cwd() == working, 'cloud working directory required')
    started = time.monotonic()
    deadline = started+spec['shards'][0]['active_seconds']
    output = working/'RECOVERED_TEACHER_OBSERVATIONS'
    output.mkdir(exist_ok=False)
    scratch = working/'RECOVERY_RUNTIME'
    scratch.mkdir(exist_ok=False)
    def alarm(*_):
        raise TimeoutError('recovery active wall cap')
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(spec['shards'][0]['active_seconds'])
    failure, result, phase = None, None, 'setup'
    try:
        require(datetime.now(timezone.utc) < datetime.fromisoformat(spec['latest_compute_start_utc']), 'start window expired')
        require(not Path('/dev/nvidia0').exists(), 'CPU-only provider session required')
        require(shutil.disk_usage(working).free >= spec['environment']['min_free_bytes'], 'insufficient cloud working disk')
        canonical = json.dumps({key: value for key, value in spec.items()
                               if key not in ('contract_id', 'latest_compute_start_utc', 'active_shard')},
                              sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        require(sha256(canonical).hexdigest() == spec['contract_id'], 'frozen recovery contract digest differs')
        require({name: sha256(code.encode()).hexdigest() for name, code in sources.items()} == spec['sources_sha256'],
                'frozen recovery code differs')
        original = spec['recovery_source']['archive']
        candidates = [p for p in Path('/kaggle/input').rglob(original['name'])
                      if p.is_file() and p.stat().st_size == original['bytes']
                      and proof(p)['sha256'] == original['sha256']]
        require(len(candidates) == 1, 'original accepted source archive absent or ambiguous')
        for name, code in sources.items():
            path = scratch/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(code, encoding='utf-8', newline='\n')
        sys.path.insert(0, str(scratch))
        import a02_cloud_runtime as setup_runtime
        original_command = setup_runtime.command
        def bounded_command(args, env, seconds):
            remaining = deadline-time.monotonic()-2
            require(remaining > 0, 'setup exhausted finite recovery budget')
            return original_command(args, env, min(seconds, remaining))
        setup_runtime.command = bounded_command
        python, env, scene, _, _ = setup_runtime.setup(spec['environment'], scratch)
        for relative, pin in spec['environment']['so100_files'].items():
            require(proof(scene/relative) == pin, 'original scene/source bytes differ')
        icd = scratch/'mesa_egl.json'
        write(icd, dict(file_format_version='1.0.0', ICD=dict(library_path='/usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0')))
        env.update(__EGL_VENDOR_LIBRARY_FILENAMES=str(icd), LIBGL_ALWAYS_SOFTWARE='1', EGL_PLATFORM='surfaceless',
                   CUDA_VISIBLE_DEVICES='', LP_NUM_THREADS='2')
        require(time.monotonic() < deadline, 'setup exhausted finite recovery budget')
        write(scratch/'contract.json', spec)
        phase = 'worker'
        command = [str(python), '-I', '-B', '-c',
                   'import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module("cloud_runtime",run_name="__main__")',
                   str(scratch), str(scratch/'contract.json'), str(scene), str(candidates[0]), str(output), str(deadline)]
        subprocess.run(command, check=True, env=env, timeout=max(.1, deadline-time.monotonic()-2))
        require((output/'RECOVERY_RESULT.json').is_file(), 'recovery child result missing')
        result = json.loads((output/'RECOVERY_RESULT.json').read_bytes())
    except Exception as error:
        failure = dict(type=type(error).__name__, phase=phase)
        if isinstance(error, (ValueError, TimeoutError)):
            failure['message'] = str(error)[:300]
    finally:
        active_finished = time.monotonic()
        signal.alarm(60)
        cleanup_started = time.monotonic()
        cleanup = dict(status='INCOMPLETE', disposable_runtime_only=True)
        try:
            require(scratch.resolve() == (working/'RECOVERY_RUNTIME').resolve()
                    and scratch.resolve().parent == working.resolve(), 'disposable runtime target differs')
            subprocess.run([sys.executable, '-I', '-B', '-c',
                'import shutil,sys;shutil.rmtree(sys.argv[1])', str(scratch)], check=True, timeout=20)
            cleanup['status'] = 'REMOVED'
        except Exception as cleanup_error:
            cleanup['error_type'] = type(cleanup_error).__name__
        cleanup['seconds'] = time.monotonic()-cleanup_started
    ledger = json.loads((output/'LEDGER.json').read_bytes()) if (output/'LEDGER.json').is_file() else None
    if result is None and (output/'RECOVERY_RESULT.json').is_file():
        result = json.loads((output/'RECOVERY_RESULT.json').read_bytes())
    counts = (result or {}).get('counts', (ledger or {}).get('counts', {}))
    runtime = json.loads((output/'NATIVE_RUNTIME.json').read_bytes()) if (output/'NATIVE_RUNTIME.json').is_file() else None
    answer = dict(contract_id=spec['contract_id'], shard=1, diagnostic_type='historical_teacher_observation_recovery',
                  status='COMPLETE' if failure is None and result and result.get('status') == 'COMPLETE' else 'INCOMPLETE',
                  source_compute=spec['recovery_source']['compute'], worker=result, ledger=ledger, counts=counts,
                  counts_semantics='verified native work; complete recovered roots require atomic root receipts',
                  returned_counts=(result or ledger or {}).get('returned_counts', {}),
                  attempted_counts=(result or ledger or {}).get('attempted_counts', {}), native_runtime=runtime,
                  failure=failure or (result or {}).get('failure'), pending=(ledger or {}).get('pending'),
                  episodes=[], samples=[], automatic_replay=False, active_seconds=active_finished-started, runtime_cleanup=cleanup,
                  controls_are_historical_recovery=True, new_policy_outcomes=False,
                  teacher_queries=0, policy_queries=0, optimizer_updates=0, training_data_admitted=False)
    write(output/'TERMINAL.json', answer)
    files = sorted(p for p in output.iterdir() if p.is_file() and p.name != 'STOP.json' and p.suffix not in ('.pending', '.tmp'))
    members = [dict(path=p.name, **proof(p)) for p in files]
    cap = spec['shards'][0]['archive_cap_bytes']
    require(sum(512+((row['bytes']+511)//512)*512 for row in members)+10240 <= cap, 'recovery archive exceeds output cap')
    archive = working/'AB_B_B02A_NATIVE.tar'
    with tarfile.open(archive, 'x', format=tarfile.USTAR_FORMAT) as tar:
        for path in files:
            tar.add(path, arcname=path.name, recursive=False)
    require(archive.stat().st_size <= cap, 'actual archive exceeds cap')
    answer['archive'] = dict(name=archive.name, **proof(archive), members=members)
    require(len(json.dumps(answer).encode()) <= 256*1024, 'compact result exceeds local cap')
    write(working/'AB_B_B02A_RESULT.json', answer)
    signal.alarm(0)
    print(json.dumps(dict(status=answer['status'], active_seconds=answer['active_seconds'], counts=counts)), flush=True)


if __name__ == '__main__':
    spec_path, scene, archive, output = map(Path, sys.argv[1:5])
    child(json.loads(spec_path.read_bytes()), scene, archive, output, float(sys.argv[5]))
