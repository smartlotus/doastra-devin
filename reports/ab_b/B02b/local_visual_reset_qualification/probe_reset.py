"""Compare one local reset with the exact archived student reset identity."""
from datetime import datetime, timezone
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import types

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[3]
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/local_visual_reset_qualification_001'


def proof(raw):
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    return json.loads(path.read_bytes())


def require(condition, text):
    if not condition:
        raise ValueError(text)


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def load_native_helper(path):
    # Keep the original bytes on disk. The pinned module never reads this alias.
    raw = path.read_bytes()
    tree = ast.parse(raw, filename=str(path))
    unused = [node for node in tree.body if isinstance(node, ast.Import)
              and len(node.names) == 1 and node.names[0].name == 'torchvision.transforms'
              and node.names[0].asname == 'transforms']
    require(len(unused) == 1 and not any(isinstance(node, ast.Name) and node.id == 'transforms'
                                         for node in ast.walk(tree)), 'helper dependency correction differs')
    tree.body.remove(unused[0])
    module = types.ModuleType('helper')
    module.__file__ = str(path)
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    sys.modules['helper'] = module
    return dict(original=proof(raw), omitted_import='torchvision.transforms as transforms',
                used_function='check_xy_pose_match')


def execute():
    started = time.monotonic()
    for marker in (ROOT / 'STOP', WORK.parent / 'STOP', WORK / 'STOP'):
        require(not marker.exists(), 'Scoped stop marker is present')
    prepared_path = WORK / 'PREPARED_001.json'
    prepared = read(prepared_path)
    require(prepared['root_id'] == 'ncal-r06' and prepared['seed'] == 955113006 and
            prepared['limits'] == dict(resets=1, executed_actions=0, physics_substeps_from_actions=0,
                                       neural_calls=0, wall_seconds=60), 'unexpected reset scope')
    require(sys.platform == 'linux' and sys.version_info[:3] == (3, 13, 15)
            and Path(sys.executable).resolve().is_relative_to((WORK / 'python').resolve()),
            'wrong local interpreter')
    require(os.environ.get('MUJOCO_GL') == 'egl' and os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1',
            'software-only Mesa EGL required')
    for relative, expected in prepared['scene'].items():
        require(proof((WORK / 'scene' / relative).read_bytes()) == expected, 'original scene member differs')
    require(not (WORK / 'RESET_ATTEMPT_001.json').exists(), 'prior reset attempt must be reconciled')

    sys.path[:0] = [str(WORK / 'site'), str(WORK / 'scene/environment/src'), str(TASK),
                    str(HERE.parent / 'matched_visual_replay_cpu')]
    import mujoco
    import numpy
    from OpenGL import GL
    helper = load_native_helper(WORK / 'scene/environment/src/helper.py')
    from env_gym_ee import PushT
    from helper import check_xy_pose_match
    from replay import _array_sha, _physical_reset_sha
    from research.ab_b.native_state import integration
    from research.ab_b.serving import prepare_history

    require(mujoco.__version__ == '3.3.7' and numpy.__version__ == '2.2.6'
            and Path(mujoco.__file__).resolve().is_relative_to(WORK / 'site'), 'original package version differs')
    library = Path(mujoco.__file__).parent / 'libmujoco.so.3.3.7'
    library_proof = proof(library.read_bytes())
    require(library_proof['sha256'] == prepared['library_sha256'], 'original MuJoCo library differs')
    scope = dict(source=prepared['source'], root_id=prepared['root_id'], seed=prepared['seed'],
                 expected=prepared['expected_reset'], limits=prepared['limits'], library=library_proof,
                 prepared=proof(prepared_path.read_bytes()), code=proof(Path(__file__).read_bytes()),
                 helper=helper, amendment=proof((HERE / 'AMENDMENT_002.md').read_bytes()),
                 python=sys.version, platform=platform.platform(), invoked_utc=datetime.now(timezone.utc).isoformat())
    write(WORK / 'RESET_ATTEMPT_001.json', scope)
    result = dict(scope, status='RESET_INCOMPLETE', reset_calls_attempted=0, reset_calls_returned=0,
                  executed_actions=0, physics_substeps_from_actions=0, neural_calls=0)
    env = None
    try:
        env = PushT(WORK / 'scene/environment/model/human_env.xml', max_steps=1000)
        require(time.monotonic() - started < 55, 'setup consumed the reset allowance')
        result['reset_calls_attempted'] = 1
        frame, _ = env.reset(seed=prepared['seed'])
        result['reset_calls_returned'] = 1
        renderer = {name: GL.glGetString(flag).decode('utf-8') for name, flag in (
            ('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION))}
        _, obs_hash = prepare_history(frame, frame, previous_step=0, current_step=0)
        _, distance, yaw = check_xy_pose_match(env.model, env.data, 'T_sign_anchor', 'T_block_anchor',
                                              pos_tol=.015, yaw_tol_deg=5)
        actual = dict(physical_root_sha256=_physical_reset_sha(env),
                      integration_sha256=_array_sha(integration(env, mujoco)),
                      observation_sha256=obs_hash, step=env.current_step,
                      dxy_m=float(distance), yaw_deg=float(yaw))
        matches = {key: expected == actual[key] for key, expected in prepared['expected_reset'].items()}
        result.update(status='EXACT_RESET_MATCH' if all(matches.values()) else 'RESET_IDENTITY_DIFFERS',
                      renderer=renderer, actual=actual, match=matches,
                      top_sha256=_array_sha(frame['cam_top']), side_sha256=_array_sha(frame['cam_side']))
    except Exception as error:
        result['failure'] = dict(type=type(error).__name__, detail=str(error)[:500])
    finally:
        if env is not None:
            env.close()
    result['elapsed_seconds'] = time.monotonic() - started
    write(WORK / 'RESET_RESULT_001.json', result)
    print(json.dumps({key: result[key] for key in ('status', 'reset_calls_attempted', 'reset_calls_returned',
                                                  'elapsed_seconds', 'executed_actions')}), flush=True)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    execute()
