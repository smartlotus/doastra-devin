"""One bounded local CPU comparison of the failed step's independent proofs."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
NATIVE = ROOT/'.runtime/ab_b_local_20261110/local_visual_reset_qualification_001'
PEER = HERE.parents[3]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(contract, source, output):
    started = time.monotonic()
    receipt = HERE/'STEP243_PROBE_SCOPE_001.json'
    scope = json.loads(receipt.read_bytes())
    attempt = output/'ATTEMPT.json'
    prepared = json.loads((NATIVE/'PREPARED_001.json').read_bytes())
    markers = ROOT/'STOP', NATIVE.parent/'STOP', output/'STOP'

    def guard():
        require(time.monotonic()-started < 60 and not any(p.exists() for p in markers),
                'local diagnostic deadline or scoped stop')

    guard()
    require(sha256(Path(__file__).read_bytes()).hexdigest() == scope['program_sha256']
            and sha256(contract.read_bytes()).hexdigest() == scope['source_contract_bytes_sha256']
            and sha256((HERE/'replay_002.py').read_bytes()).hexdigest() == scope['replay_002_sha256'],
            'frozen local diagnostic identity changed')
    for relative, pin in prepared['scene'].items():
        body = (NATIVE/'scene'/relative).read_bytes()
        require(len(body) == pin['bytes'] and sha256(body).hexdigest() == pin['sha256'], 'native scene changed')
    require(sys.platform == 'linux' and sys.version_info[:3] == (3, 13, 15)
            and Path(sys.executable).resolve().is_relative_to((NATIVE/'python').resolve())
            and os.environ.get('MUJOCO_GL') == 'egl' and os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1',
            'qualified local CPU software runtime required')
    sys.path[:0] = [str(NATIVE/'site'), str(NATIVE/'scene/environment/src'), str(PEER)]
    original = module('original_local_reset', HERE.parent/'local_visual_reset_qualification/probe_reset.py')
    original.load_native_helper(NATIVE/'scene/environment/src/helper.py')
    import mujoco as mj
    import numpy as np
    from env_gym_ee import PushT
    from helper import check_xy_pose_match
    from research.ab_b.native_state import integration, restore
    from research.ab_b.serving import prepare_history
    replay = module('research.ab_b.step243_archive_parser', HERE/'replay_002.py')
    lib = Path(mj.__file__).parent/'libmujoco.so.3.3.7'
    require(mj.__version__ == '3.3.7' and np.__version__ == '2.2.6'
            and sha256(lib.read_bytes()).hexdigest() == prepared['library_sha256'], 'native libraries changed')
    spec = json.loads(contract.read_bytes())
    root = spec['roots'][0]
    require((root['root_id'], root['cut_after_executed_control']) == ('b02ag-r02', 234), 'unexpected prefix root')
    members = replay.read_archive(source, spec['recovery_source']['archive'])
    archived = replay.archived_root(members, root, replay.source_summary(members)[0], replay.ROOTS[0])
    controls = [control for block in archived['blocks'] for control in block['controls']][:9]
    require([row['step'] for row in controls] == list(range(235, 244)), 'unexpected prefix clock')
    guard()
    original.write(attempt, dict(scope=scope, utc=datetime.now(timezone.utc).isoformat()))
    counters = dict(resets=0, restores=0, controls=0, physics_steps=0)
    rows, failure, env = [], None, None
    try:
        env = PushT(NATIVE/'scene/environment/model/human_env.xml', max_steps=1000)
        guard()
        counters['resets'] += 1
        frame, _ = env.reset(seed=root['reset_seed'])
        _, observed = prepare_history(frame, frame, previous_step=0, current_step=0)
        reset = archived['reset']
        require(replay.physical_reset_sha(env) == reset['physical_root_sha256']
                and replay.array_sha(integration(env, mj)) == reset['integration_sha256']
                and observed == reset['observation_sha256'], 'original reset identity differs')
        guard()
        counters['restores'] += 1
        window, pending, _ = restore(env, mj, archived['packet'], binding=replay.SOURCE_CONTRACT)
        require(not len(pending) and replay.array_sha(integration(env, mj)) == archived['anchor']['integration_sha256'],
                'original cut restore differs')
        for expected in controls:
            guard()
            action = np.array(expected['action'], dtype=np.float32)
            counters['controls'] += 1
            counters['physics_steps'] += 50
            frame, _, succeeded, truncated, info = env.step(action)
            step = env.current_step
            window, obs = prepare_history(window[-1], frame, previous_step=step-1, current_step=step)
            actual = dict(step=step, action=action.tolist(), success=bool(succeeded), truncated=bool(truncated),
                          dxy_m=float(info['dxy']), yaw_deg=float(info['dyaw']), observation_sha256=obs,
                          integration_sha256=replay.array_sha(integration(env, mj)))
            matches = {name: actual[name] == expected[name] for name in actual}
            require(math.isfinite(actual['dxy_m']) and math.isfinite(actual['yaw_deg']), 'nonfinite readout')
            a, b = (struct.unpack('>Q', struct.pack('>d', value))[0]
                    for value in (actual['dxy_m'], expected['dxy_m']))
            rows.append(dict(step=step, fields_equal=matches, dxy_ulp=abs(a-b), actual=actual, expected=expected))
            # Scalar computations may round differently. Pixel/state hashes and outcomes are exact.
            require(all(matches[k] for k in matches if k not in ('dxy_m', 'yaw_deg')),
                    'native state, input, action, clock or terminal identity differs')
    except Exception as error:
        failure = dict(type=type(error).__name__, message=str(error)[:300])
    finally:
        if env is not None:
            env.close()
    answer = dict(status='NINE_CONTROL_HASH_PROBE_PASS' if failure is None and len(rows) == 9 else 'INCOMPLETE',
                  failure=failure, counters_attempted=counters, rows=rows, seconds=time.monotonic()-started,
                  interpreter=sys.version, backend='Ubuntu WSL local Mesa software renderer', neural_calls=0,
                  optimizer_updates=0, raw_output_written=False, coverage_recovery=False,
                  scope_sha256=sha256(receipt.read_bytes()).hexdigest())
    original.write(output/'RESULT.json', answer)
    print(json.dumps({k:v for k,v in answer.items() if k != 'rows'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('contract', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    original_bytes = sys.stdin.buffer.read(25_047_041)
    require(len(original_bytes) == 25_047_040, 'bounded exact original archive required')
    run(args.contract, original_bytes, args.output)
