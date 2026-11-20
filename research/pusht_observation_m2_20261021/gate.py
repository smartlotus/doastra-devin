"""Qualify continuous original World observations, never restored-forward caches.

Import/preparation is stdlib-only and performs no native calls. Runtime uses the
unchanged M1 loader/ledger and frozen original World; no teacher function changes.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import signal
import sys
import time

CAPS = dict(model_constructors=1, data_constructors=2, renderer_constructors=1,
            technical_reset=1, forward_calls=1, engineering_restores=0,
            renders=6, live_controls=49, live_physics=2450)
API_CAPS = dict(mj_step=2450, mj_forward=1, mj_resetDataKeyframe=1,
                mj_step1=0, mj_step2=0, mj_resetData=0, mj_setState=0)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def remaining_outer_timer(previous, elapsed):
    """Restore elapsed time, never restart a parent's lease alarm from zero."""
    delay, interval = previous
    return (max(.001, delay - elapsed), interval) if delay > 0 else (0., interval)


def replay_observations(world, initial, trace, frames, numeric_check):
    """Same reset/step/read order as M1 A; no direct forward/restore operation."""
    require(len(trace['actions']) == 49 and len(trace['states']) == 50
            and set(frames) == {0, 1, 49}, 'Fixed technical fixture shape required')
    actual = world.reset(initial['packet']['seed'], initial['packet']['delta'], kind='technical_reset')
    comparisons = []
    for index in range(50):
        if index:
            actual = world.step(world.live, trace['actions'][index - 1], 'live')
            world.ledger.commit()
        numeric = numeric_check(trace['states'][index], actual)
        require(all(item['passed'] for item in numeric.values()), 'Production numeric mismatch at' + str(index))
        if index not in frames:
            continue
        images = world.images()
        cameras = {}
        for name in ('cam_top', 'cam_side'):
            image, expected = images[name], frames[index]['pixels'][name]
            require(image.shape == expected.shape == (224, 224, 3)
                    and str(image.dtype) == str(expected.dtype) == 'uint8', 'RGB shape/type drift')
            actual_bytes, expected_bytes = image.tobytes(), expected.tobytes()
            require(len(actual_bytes) == len(expected_bytes) == 224 * 224 * 3, 'RGB byte length drift')
            cameras[name] = dict(equal=actual_bytes == expected_bytes,
                actual_sha256=hashlib.sha256(actual_bytes).hexdigest(),
                expected_sha256=hashlib.sha256(expected_bytes).hexdigest())
        comparisons.append(dict(frame=index, numeric=numeric, cameras=cameras))
        require(all(item['equal'] for item in cameras.values()), 'Production RGB mismatch at' + str(index))
    return comparisons


class LimitedCalls:
    def __init__(self, module, ledger):
        self.module, self.ledger, self.original = module, ledger, {}

    def __enter__(self):
        for name, cap in API_CAPS.items():
            original = getattr(self.module, name)
            self.original[name] = original
            def call(*args, _name=name, _cap=cap, _original=original, **kwargs):
                self.ledger.tick()
                require(self.ledger.api[_name] < _cap, 'Observation qualification API cap: ' + _name)
                self.ledger.api[_name] += 1
                return _original(*args, **kwargs)
            setattr(self.module, name, call)
        return self

    def __exit__(self, *unused):
        for name, original in self.original.items():
            setattr(self.module, name, original)
        self.ledger.persist()


def run(package, output, contract, deadline):
    """Future integrated qualification only; M2 preparation never calls this."""
    package, output = Path(package), Path(output)
    require(contract['status'] == 'PREPARED_NOT_LAUNCH_AUTHORITY', 'Observation contract status differs')
    digest = hashlib.sha256(json.dumps({k: v for k, v in contract.items() if k != 'contract_id'},
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    require(digest == contract['contract_id'] and contract['native_caps'] == CAPS
            and contract['public_api_caps'] == API_CAPS, 'Observation contract content/caps drift')
    require(not output.exists(), 'Do not replay an opened qualification')
    for relative, checksum in contract['production_assets'].items():
        path = package / relative
        path.resolve().relative_to(package.resolve())
        require(sha(path) == checksum, 'Frozen production input drift: ' + relative)
    require(sha(Path(__file__)) == contract['gate_sha256'], 'New gate source drift')
    from scripts.colab_cli_20261020 import saved_timing_native as m1
    require(sha(Path(m1.__file__)) == contract['M1_worker_sha256'], 'M1 helper drift')
    m1.verify_platform_environment()
    old = json.loads((package / 'metadata/OLD_NATIVE_ENVIRONMENT.json').read_text())
    # Revision A1 (owner-authorized 2026-10-31): accept the python migration documented
    # by the hash-recorded native binding, whose scientific pins (native VERSIONS,
    # mujoco library sha, original python) are all re-verified here.
    migrated = False
    binding_path = Path('/mnt/workspace/AMD_NATIVE_BINDING.json')
    if binding_path.is_file():
        nb = json.loads(binding_path.read_text())
        migrated = (nb.get('migration') == 'PYTHON_BUILD_ONLY_NATIVE_DISTRIBUTIONS_AND_LIBRARY_UNCHANGED'
                    and nb.get('runtime', {}).get('python_minor') == list(sys.version_info[:2])
                    and nb.get('runtime', {}).get('library_sha256') == old['mujoco_library_sha256']
                    and nb.get('original_python') == old['python'])
    require((sys.version == old['python'] or migrated) and all(importlib.metadata.version(k) == value
            for k, value in old['versions'].items()), 'Original native environment differs')
    initial, trace, frames = m1.load_fixture(package / 'qualification_fixture.tar', contract['fixture_sha256'])
    output.mkdir(parents=True)
    m1.write(output / 'OPENED.json', dict(contract_id=contract['contract_id'],
        fixture_root=2036102999, scientific_roots=0, started_wall=time.time(), pid=os.getpid()))
    class Ledger(m1.Ledger):
        def charge(self, key, count=1):
            require(key in CAPS and self.used[key] + count <= CAPS[key], 'A-only native cap: ' + key)
            super().charge(key, count)
    ledger = Ledger(output, min(deadline, time.time() + 180))
    require(ledger.deadline > time.time(), 'No qualification time remaining')
    world = None
    comparisons = []
    status, error = 'INCOMPLETE', None
    timer_started = time.monotonic()
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    previous = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Qualification180s cap')))
    duration = ledger.deadline - time.time()
    signal.setitimer(signal.ITIMER_REAL, min(duration, old_timer[0]) if old_timer[0] > 0 else duration)
    try:
        from pusht_r2.world import World
        from pusht_r2.rules import replay_errors
        import mujoco as mj
        require(sha(Path(mj.__file__).parent / 'libmujoco.so.3.3.7') == old['mujoco_library_sha256'],
                'Original native library drift')
        with LimitedCalls(mj, ledger):
            world = World(dict(scene=str(package / 'scene/human_env.xml')), ledger)
            comparisons = replay_observations(world, initial, trace, frames, replay_errors)
            require(ledger.used == CAPS and ledger.api == API_CAPS and ledger.pending is None,
                    'Incomplete continuous qualification accounting')
            status = 'PASS_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION'
    except BaseException as exc:
        error = type(exc).__name__
    finally:
        if world is not None:
            try:
                world.close()
            except BaseException as exc:
                status, error = 'INCOMPLETE', 'Teardown:' + type(exc).__name__
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        signal.setitimer(signal.ITIMER_REAL, *remaining_outer_timer(old_timer, time.monotonic() - timer_started))
        ledger.persist()
        m1.write(output / 'RESULT.json', dict(status=status, error_type=error, comparisons=comparisons,
            charged=ledger.used, public_api_calls=ledger.api, pending=ledger.pending,
            contract_id=contract['contract_id'], scientific_roots=0, formal_updates=0,
            old_gate='FAIL_UNCHANGED', observation_boundary='ORIGINAL_WORLD_POST_STEP_WITHOUT_EXTRA_FORWARD'))
        m1.write(output / 'PHASE_EXIT.json', dict(status=status, pid=os.getpid(),
            exited_phase_wall=time.time(), contract_id=contract['contract_id'],
            meaning='Qualification function closed; not a claim that the collector process exited'))
    return status
