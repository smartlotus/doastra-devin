"""Versioned AMD Python binding; unchanged historical native replay semantics.

Imports are stdlib-only. bind/precompute probe actual HIP metadata on Linux;
only run/integrated_qualification execute the original native replay.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

SCHEMA = 'pi0.amd.native.python.binding.v1'
CONTRACT = 'd23d870f31170be73a3df450b66cad81619d8473ed1e8bb1c9e9a4fd60262107'
HISTORICAL = '0be10a33afb24d2605f859521799129d339b36b05f6d78ad4307438149e0161b'
LIBRARY = '23841520ecf60ad648405674a757f260949f7cf6b44deb284398b9851b3f061d'
VERSIONS = {'mujoco': '3.3.7', 'numpy': '2.2.6', 'pillow': '11.3.0', 'PyOpenGL': '3.1.10', 'glfw': '2.11.0'}
CAPS = dict(model_constructors=1, data_constructors=2, renderer_constructors=1,
            technical_reset=1, forward_calls=1, engineering_restores=0,
            renders=6, live_controls=49, live_physics=2450)
API_CAPS = dict(mj_step=2450, mj_forward=1, mj_resetDataKeyframe=1,
                mj_step1=0, mj_step2=0, mj_resetData=0, mj_setState=0)
PASS = 'PASS_AMD_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION'
SOURCE_PATHS = (
    'research/pi0_modelscope_native_20261028/gate.py',
    'research/pusht_observation_m2_20261021/gate.py',
    'scripts/colab_cli_20261020/saved_timing_native.py',
    'research/matched_labeler/packet.py',
    'research/pusht_pool_a160_20261021_v1/common.py',
    'research/pi0_min_train_20261021/science_next/native.py',
    'research/pi0_min_train_20261021/science_next/adapter.py',
    'research/pi0_min_train_20261021/science_next/durable.py',
)
PREFLIGHT_FILES = ('RUN.json', 'RESULT.json', 'tensor_result.json', 'pip_freeze.stdout', 'pip_check.stdout')


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            result.update(block)
    return result.hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def space(path):
    require(shutil.disk_usage(path).free >= 3*1024**3, 'Below 3GiB disk floor')


def validate_contract(contract):
    require(contract['contract_id'] == CONTRACT and
            digest({k: v for k, v in contract.items() if k != 'contract_id'}) == CONTRACT,
            'Exact original observation contract required')
    require(contract['status'] == 'PREPARED_NOT_LAUNCH_AUTHORITY' and
            contract['native_caps'] == CAPS and contract['public_api_caps'] == API_CAPS and
            contract['native_wall_seconds_max'] == 180 and contract['frames'] == [0, 1, 49] and
            contract['fixture_root'] == 2036102999, 'Original replay scope differs')
    require(contract['production_assets']['metadata/OLD_NATIVE_ENVIRONMENT.json'] == HISTORICAL,
            'Historical metadata identity differs')


def sources():
    project = Path(__file__).resolve().parents[2]
    return {name: sha(project/name) for name in SOURCE_PATHS}


def verified_module(name, relative, amd_binding):
    """Check the actual imported module, including a preloaded name shadow."""
    expected_path = (Path(__file__).resolve().parents[2]/relative).resolve()
    require(relative in SOURCE_PATHS and relative in amd_binding['sources'], 'Imported module absent from source binding')
    value = importlib.import_module(name)
    actual = getattr(value, '__file__', None)
    require(actual and Path(actual).resolve() == expected_path, 'Imported module path differs: '+name)
    require(sha(actual) == amd_binding['sources'][relative], 'Imported module hash differs: '+name)
    return value


def package_identity(package, contract):
    validate_contract(contract)
    package = Path(package).resolve()
    for relative, expected in contract['production_assets'].items():
        path = (package/relative).resolve(); path.relative_to(package)
        require(path.is_file() and sha(path) == expected, 'Original package asset differs: '+relative)
    old = read(package/'metadata/OLD_NATIVE_ENVIRONMENT.json')
    require(old['versions'] == VERSIONS and old['mujoco_library_sha256'] == LIBRARY,
            'Historical native versions/library differ')
    current = sources()
    require(current['research/pusht_observation_m2_20261021/gate.py'] == contract['gate_sha256'] and
            current['scripts/colab_cli_20261020/saved_timing_native.py'] == contract['M1_worker_sha256'],
            'Original replay/helper source differs')
    return old, current


def validate_runtime(runtime, old):
    require(runtime['platform'] == 'linux' and runtime['python_minor'] == [3, 12], 'Actual Linux Python3.12 required')
    require(runtime['versions'] == VERSIONS and runtime['library_sha256'] == LIBRARY,
            'Native distributions or native binary changed; Python-only migration permitted')
    require(old['versions'] == runtime['versions'] and old['mujoco_library_sha256'] == runtime['library_sha256'],
            'Native runtime differs from historical environment')
    require(runtime['hip'] and runtime['cuda_build'] is None and runtime['available'] and runtime['architecture'],
            'Actual available HIP device required')
    require(runtime['mujoco_gl'] == 'osmesa' and runtime['pyopengl_platform'] == 'osmesa',
            'Explicit Linux OSMesa environment required')


def observe_runtime():
    """Actual host observation; no MuJoCo import, model construction or tensor work."""
    require(sys.platform == 'linux' and sys.version_info[:2] == (3, 12), 'Linux3.12 before GPU imports required')
    import torch
    available = torch.cuda.is_available()
    require(torch.version.hip and available and torch.cuda.device_count() > 0, 'HIP device unavailable')
    props = torch.cuda.get_device_properties(0)
    library = Path(importlib.metadata.distribution('mujoco').locate_file('mujoco/libmujoco.so.3.3.7')).resolve()
    return dict(platform=sys.platform, python_minor=list(sys.version_info[:2]), python=sys.version,
        executable=os.path.abspath(sys.executable), prefix=sys.prefix,
        versions={name: importlib.metadata.version(name) for name in VERSIONS},
        library_path=str(library), library_sha256=sha(library),
        torch=torch.__version__, torch_file=torch.__file__, hip=torch.version.hip,
        cuda_build=torch.version.cuda, available=available, device=props.name,
        architecture=getattr(props, 'gcnArchName', None),
        mujoco_gl=os.environ.get('MUJOCO_GL'), pyopengl_platform=os.environ.get('PYOPENGL_PLATFORM'))


def preflight_identity(preflight, runtime):
    preflight = Path(preflight).resolve()
    result, tensor, run = (read(preflight/name) for name in ('RESULT.json', 'tensor_result.json', 'RUN.json'))
    require(result['status'] == 'SMALL_TENSOR_PASS_NOT_PI0', 'Real HIP small-tensor preflight required')
    require(set(result['stages']) == {'original', 'pip_freeze', 'pip_check', 'hip_tensor'} and
            all(r['returncode'] == 0 and not r['timeout'] for r in result['stages'].values()), 'Preflight stages incomplete')
    require(run['python'] == runtime['python'] and
            (tensor['torch'], tensor['hip'], tensor['name'], tensor['architecture']) ==
            (runtime['torch'], runtime['hip'], runtime['device'], runtime['architecture']) and
            tensor['bf16_backward'] is True and tensor['exact_cpu_reload'] is True,
            'Actual runtime differs from successful HIP preflight')
    return {name: sha(preflight/name) for name in PREFLIGHT_FILES}


def bind(package, contract, preflight, output):
    output = Path(output)
    require(not output.exists(), 'Binding output exists; never overwrite')
    old, source = package_identity(package, contract)
    runtime = observe_runtime(); validate_runtime(runtime, old)
    receipts = preflight_identity(preflight, runtime)
    space(output.parent)
    value = dict(schema=SCHEMA, original_contract_id=CONTRACT, historical_metadata_sha256=HISTORICAL,
        original_contract_sha256=digest(contract), original_python=old['python'],
        migration='PYTHON_BUILD_ONLY_NATIVE_DISTRIBUTIONS_AND_LIBRARY_UNCHANGED',
        preflight=str(Path(preflight).resolve()), preflight_files=receipts,
        runtime=runtime, sources=source, created_epoch=time.time(), actual_native_calls=0,
        status='AMD_NATIVE_ENVIRONMENT_BOUND_NOT_REPLAYED')
    value['binding_sha256'] = digest(value)
    write(output, value)
    return value


def validate_binding(value, contract, old, source, runtime, receipts):
    require(value['schema'] == SCHEMA and value['original_contract_id'] == CONTRACT and
            value['historical_metadata_sha256'] == HISTORICAL and value['original_contract_sha256'] == digest(contract),
            'Binding historical identity differs')
    require(value['binding_sha256'] == digest({k: v for k, v in value.items() if k != 'binding_sha256'}),
            'Binding digest differs')
    require(value['status'] == 'AMD_NATIVE_ENVIRONMENT_BOUND_NOT_REPLAYED' and value['actual_native_calls'] == 0 and
            value['migration'] == 'PYTHON_BUILD_ONLY_NATIVE_DISTRIBUTIONS_AND_LIBRARY_UNCHANGED', 'Invalid binding scope')
    validate_runtime(runtime, old)
    require(value['original_python'] == old['python'] and value['runtime'] == runtime and
            value['sources'] == source and value['preflight_files'] == receipts,
            'Bound actual runtime/source/preflight changed')


def precompute(package, observation_contract, amd_binding):
    """Mandatory before provider/model/native calls; no replay acceptance produced."""
    old, source = package_identity(package, observation_contract)
    runtime = observe_runtime()
    receipts = preflight_identity(amd_binding['preflight'], runtime)
    validate_binding(amd_binding, observation_contract, old, source, runtime, receipts)
    return dict(status='AMD_NATIVE_ENVIRONMENT_BOUND_NOT_REPLAYED',
                binding_sha256=amd_binding['binding_sha256'], actual_native_calls=0)


def run(package, output, contract, deadline, *, amd_binding):
    """One exact49-control replay, same original comparisons and API ledger."""
    package, output = Path(package).resolve(), Path(output)
    require(not output.exists(), 'Do not replay an opened qualification')
    precompute(package, contract, amd_binding)
    require(time.time() < deadline, 'No parent wall time remaining')
    space(output.parent)
    original = verified_module('research.pusht_observation_m2_20261021.gate',
                               'research/pusht_observation_m2_20261021/gate.py', amd_binding)
    replay_observations, LimitedCalls, remaining_outer_timer = (
        original.replay_observations, original.LimitedCalls, original.remaining_outer_timer)
    m1 = verified_module('scripts.colab_cli_20261020.saved_timing_native',
                         'scripts/colab_cli_20261020/saved_timing_native.py', amd_binding)
    verified_module('research.matched_labeler.packet', 'research/matched_labeler/packet.py', amd_binding)
    verified_module('research.pusht_pool_a160_20261021_v1.common',
                    'research/pusht_pool_a160_20261021_v1/common.py', amd_binding)
    m1.verify_platform_environment()
    initial, trace, frames = m1.load_fixture(package/'qualification_fixture.tar', contract['fixture_sha256'])
    output.mkdir(exist_ok=False)
    write(output/'OPENED.json', dict(contract_id=CONTRACT, amd_binding_sha256=amd_binding['binding_sha256'],
          fixture_root=2036102999, scientific_roots=0, started_wall=time.time(), pid=os.getpid()))
    class Ledger(m1.Ledger):
        def charge(self, key, count=1):
            require(key in CAPS and self.used[key]+count <= CAPS[key], 'A-only native cap: '+key)
            super().charge(key, count)
    ledger = Ledger(output, min(deadline, time.time()+180))
    world = None; comparisons = []; status = 'INCOMPLETE'; error = None
    started = time.monotonic()
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    previous = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Qualification180s cap')))
    duration = max(.001, ledger.deadline-time.time())
    signal.setitimer(signal.ITIMER_REAL, min(duration, old_timer[0]) if old_timer[0] > 0 else duration)
    sys.path.insert(0, str(package))
    try:
        from pusht_r2.world import World
        from pusht_r2.rules import replay_errors
        import mujoco as mj
        require(sha(sys.modules[World.__module__].__file__) == contract['production_assets']['pusht_r2/world.py'] and
                sha(sys.modules[replay_errors.__module__].__file__) == contract['production_assets']['pusht_r2/rules.py'],
                'Imported native source differs from verified package')
        require(sha(Path(mj.__file__).parent/'libmujoco.so.3.3.7') == LIBRARY, 'Actual imported native library differs')
        with LimitedCalls(mj, ledger):
            world = World(dict(scene=str(package/'scene/human_env.xml')), ledger)
            comparisons = replay_observations(world, initial, trace, frames, replay_errors)
            require(ledger.used == CAPS and ledger.api == API_CAPS and ledger.pending is None,
                    'Incomplete continuous qualification accounting')
            status = PASS
    except BaseException as exc:
        error = type(exc).__name__
    finally:
        if world is not None:
            try:
                world.close()
            except BaseException as exc:
                status, error = 'INCOMPLETE', 'Teardown:'+type(exc).__name__
        sys.path.pop(0)
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        signal.setitimer(signal.ITIMER_REAL, *remaining_outer_timer(old_timer, time.monotonic()-started))
        ledger.persist()
        write(output/'RESULT.json', dict(status=status, error_type=error, comparisons=comparisons,
            charged=ledger.used, public_api_calls=ledger.api, pending=ledger.pending,
            contract_id=CONTRACT, amd_binding_sha256=amd_binding['binding_sha256'],
            scientific_roots=0, formal_updates=0, historical_gate='UNCHANGED_NOT_RECLASSIFIED',
            observation_boundary='ORIGINAL_WORLD_POST_STEP_WITHOUT_EXTRA_FORWARD'))
        write(output/'PHASE_EXIT.json', dict(status=status, pid=os.getpid(), exited_phase_wall=time.time(),
            contract_id=CONTRACT, meaning='Function closed; not process exit or provider release'))
    return status


def integrated_qualification(package, output, observation_contract, backend_binding,
                             identity, deadline, server_factory, *, amd_binding):
    """Same original observation49 then prefix6, retaining World/server for Base12."""
    precompute(package, observation_contract, amd_binding)
    require(backend_binding['action_policy']['status'] == 'R0_ACCEPTED_EXPERT_ENVELOPE_DEVELOPMENT_ONLY',
            'Action policy scope differs')
    native = verified_module('research.pi0_min_train_20261021.science_next.native',
                             'research/pi0_min_train_20261021/science_next/native.py', amd_binding)
    durable = verified_module('research.pi0_min_train_20261021.science_next.durable',
                              'research/pi0_min_train_20261021/science_next/durable.py', amd_binding)
    verified_module('research.pi0_min_train_20261021.science_next.adapter',
                    'research/pi0_min_train_20261021/science_next/adapter.py', amd_binding)
    construct_world = native.construct_world
    Ledger, qualify_prefix, native_write = durable.Ledger, durable.qualify_prefix, durable.write
    output = Path(output); space(output.parent); output.mkdir(exist_ok=False)
    native_write(output/'OPENED.json', dict(identity=identity, epoch=time.time(), amd_binding_sha256=amd_binding['binding_sha256']))
    world = ledger = None
    try:
        require(run(package, output/'observation49', observation_contract, deadline, amd_binding=amd_binding) == PASS,
                'AMD exact observation replay failed; no prefix or science')
        caps = dict(model_constructors=1, data_constructors=2, renderer_constructors=1,
                    evaluation_resets=25, forward_calls=25, renders=48062,
                    live_controls=24006, live_physics=1200300)
        ledger = Ledger(output/'EVALUATION_LEDGER.json', caps, deadline)
        world = construct_world(package, backend_binding, ledger)
        native_write(output/'MODEL_CONSTRUCTION_ENTERED.json', dict(epoch=time.time()))
        server = server_factory()
        cfg = server.policy.config
        require((cfg.chunk_size, cfg.n_action_steps, cfg.num_inference_steps) == (16, 6, 10), 'Serving configuration differs')
        native_write(output/'MODEL_CONSTRUCTION_RETURNED.json', dict(epoch=time.time()))
        policy = backend_binding['action_policy']
        result = qualify_prefix(output/'prefix6', identity, world, server, root=2036305999,
                    inference_seed=2036305999+1000000+7101, bounds=(policy['low'], policy['high']))
        native_write(output/'RESULT.json', dict(status='AMD_QUALIFICATION_COMPLETE_NOT_SCIENCE',
            observation49=PASS, prefix6=result['status'], identity=identity, amd_binding_sha256=amd_binding['binding_sha256']))
        return world, server, ledger
    except BaseException as error:
        if world is not None:
            try:
                world.close()
            except BaseException as close_error:
                native_write(output/'TEARDOWN_ERROR.json', dict(error_type=type(close_error).__name__))
        if ledger is not None:
            ledger.persist()
        native_write(output/'FAILED.json', dict(status='AMD_QUALIFICATION_FAILED_NO_SCIENCE',
                                              error_type=type(error).__name__, identity=identity))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['bind', 'check'])
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--contract', required=True, type=Path)
    parser.add_argument('--preflight', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--binding', type=Path)
    args = parser.parse_args(); contract = read(args.contract)
    if args.stage == 'bind':
        if not args.preflight or not args.output:
            parser.error('bind requires --preflight and --output')
        result = bind(args.package, contract, args.preflight, args.output)
    else:
        if not args.binding:
            parser.error('check requires --binding')
        result = precompute(args.package, contract, read(args.binding))
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
