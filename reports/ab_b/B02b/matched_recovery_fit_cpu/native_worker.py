"""Qualify the four CPU-trained heads and run the unchanged native task."""
import argparse
from hashlib import sha256
import io
from pathlib import Path
import sys

import numpy as np
import torch

from .b02a_worker import WorkStopped, episode
from .bottleneck_cloud import file_proof
from matched_worker import archive_member, load_cache, mounted_archive
from .native_calibration_worker import NativeLedger, ObservedEnv, compressed, model_mapping, prefix
from .native_policy import FTE6
from .qualification import commit, physical_reset_sha, read
from .serving import STATE_NAMES, prepare_history


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified_history(spec, data):
    mounted = Path('/kaggle/input')
    paths = [path for path in mounted.rglob('AB_B_BOTTLENECK_INPUT.json')
             if file_proof(path)['sha256'] == spec['input_manifest_sha256']]
    require(len(paths) == 1, 'exact historical source manifest required')
    path, = paths
    row = read(path)['episodes'][0]
    require(data['anchors'][0] == 0 and data['ancestors'][0] == row['ancestor'], 'cache anchor differs')
    history_file = path.parent/row['file']
    require(file_proof(history_file) == {k: row[k] for k in ('bytes', 'sha256')}, 'first episode source differs')
    with np.load(history_file, allow_pickle=False) as npz:
        frame = {name: npz[name][0] for name in ('cam_top', 'cam_side')}
        frame.update(zip(STATE_NAMES, npz['joint_state'][0], strict=True))
    history, digest = prepare_history(frame, frame, previous_step=0, current_step=0)
    require(digest == data['history_sha256'][0], 'first observation history differs')
    return history


def checked_model(reference, stage, spec, archive, data, history, ledger):
    tag = f"{stage['arm']}_{stage['seed']}"
    expected = stage['checkpoint']
    body = archive_member(archive, expected['path'], {k: expected[k] for k in ('bytes', 'sha256')})
    payload = torch.load(io.BytesIO(body), map_location='cpu', weights_only=False)
    binding = payload['binding']
    require(payload['schema'] == 'ab-b-matched-recovery-head-v1' and payload['completed_updates'] == 500
            and (binding['contract_id'], binding['tag'], binding['seed'], binding['arm']) ==
                (spec['fit_contract'], tag, stage['seed'], stage['arm'])
            and binding['input_cache'] == spec['cache']['member'], 'fit endpoint identity differs')
    model = payload['model']
    require(np.array_equal(reference.minimum, data['minimum'])
            and np.array_equal(reference.span, data['span'])
            and np.array_equal(model['minimum'].numpy(), reference.minimum)
            and np.array_equal(model['span'].numpy(), reference.span), 'action normalization differs')
    weights = {name.removeprefix('base.'): tensor for name, tensor in model.items() if name.startswith('base.')}
    reference.head.net.load_state_dict(weights, strict=True)
    prediction_pin = stage['final_predictions']
    prediction_bytes = archive_member(archive, tag+'_FINAL.npz', prediction_pin)
    with np.load(io.BytesIO(prediction_bytes), allow_pickle=False) as predictions:
        expected = predictions['physical_m'][0]
    ledger.reserve('historical batch1 native endpoint parity', fte_queries=1)
    condition, observed = reference.chunk(history, return_feature=True)
    ledger.finish()
    error = float(np.max(np.abs(expected-observed)))
    require(error <= spec['cross_backend_max_abs_m'], 'native versus CPU cached prediction exceeds tolerance')
    return dict(id=tag, checkpoint=stage['checkpoint'], max_abs_action_error_m=error,
                condition_max_abs_difference=float(np.max(np.abs(condition-data['conditions'][0]))),
                native_action_sha256=sha256(observed.tobytes()).hexdigest(),
                cpu_action_sha256=sha256(expected.tobytes()).hexdigest())


def run(spec, output, env_source, scene, teacher, heads, deadline):
    import mujoco as mj
    sys.path.insert(0, str(env_source))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    ledger = NativeLedger(output, spec['active_shard'], spec, deadline)
    stage = spec['shards'][spec['active_shard']-1]
    result = dict(contract_id=spec['contract_id'], shard=spec['active_shard'], status='INCOMPLETE',
                  mode=spec['mode'], evaluations=[], episodes=[], samples=[], physical_roots={},
                  parities=[], prefixes=[], failure=None, automatic_replay=False)
    env = None

    def persist():
        result.update(counts=dict(ledger.counts), pending=ledger.pending)
        commit(output/'SHARD_RESULT.json', result)

    persist()
    try:
        ledger.guard()
        require(torch.cuda.is_available() and torch.cuda.get_device_name(0) == 'Tesla T4', 'qualified Tesla T4 required')
        require(mj.__version__ == '3.3.7' and file_proof(Path(mj.__file__).parent/'libmujoco.so.3.3.7')['sha256']
                == spec['mujoco_library_sha256'], 'native MuJoCo library differs')
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        cache_root = Path('/kaggle/input')
        data, *_ = load_cache(mounted_archive(cache_root, spec['cache']['archive']), spec)
        archive = mounted_archive(cache_root, spec['fit_archive'])
        history = verified_history(spec, data)
        reference = FTE6(teacher, heads, spec['teacher_files'], spec['head_files'], 6101, 'cuda:0',
                         teacher_encoder_tensor_sha=spec['encoder_tensor_sha256'])
        env = PushT(scene, max_steps=1000)
        require(env.model.opt.timestep == .002 and env.max_steps == 1000, 'native clock or horizon differs')
        env.renderer._gl_context.make_current()
        from OpenGL import GL
        vendor = GL.glGetString(GL.GL_VENDOR).decode()
        require(spec['render_vendor'] in vendor, 'native renderer differs')
        result['render_vendor'] = vendor
        commit(output/'PHYSICS_MODEL_MAP.json', model_mapping(env, mj))
        if spec['mode'] == 'qualification':
            for root in spec['evaluation_roots']:
                ledger.reserve('prospective development reset qualification', resets=1)
                frame, _ = env.reset(seed=root['reset_seed'])
                physical = physical_reset_sha(env)
                success, *_ = check_xy_pose_match(env.model, env.data, 'T_sign_anchor', 'T_block_anchor',
                                                   pos_tol=.015, yaw_tol_deg=5.)
                require(physical not in spec['forbidden_reset_sha256'] and physical not in result['physical_roots'].values()
                        and not success and all(np.std(frame[name]) >= 5 for name in ('cam_top', 'cam_side'))
                        and not np.array_equal(frame['cam_top'], frame['cam_side']), 'prospective reset is inadmissible')
                ledger.finish()
                result['physical_roots'][root['id']] = physical
                persist()
        for model_index in stage['endpoint_indexes']:
            ledger.guard()
            model = spec['endpoints'][model_index]
            parity = checked_model(reference, model, spec, archive, data, history, ledger)
            result['parities'].append(parity)
            tag = parity['id']
            if spec['mode'] == 'qualification':
                row = prefix(env, mj, check_xy_pose_match, reference, {'id': tag}, ledger, spec, output)
                result['prefixes'].append(row)
                persist()
                require(row['classification'] == 'POLICY_OUTCOME' and row['queries'] >= 1,
                        'head native-prefix qualification failed')
            else:
                for root in spec['evaluation_roots']:
                    execution = dict(id=tag+'__'+root['id'], reset_seed=root['reset_seed'])
                    observer = output/(execution['id']+'_PHYSICS.jsonl')
                    with observer.open('x', encoding='utf-8') as stream:
                        row, _ = episode(ObservedEnv(env, mj, stream), mj, check_xy_pose_match, ledger, execution,
                                         'fte6', reference, None, spec['expected_paired_roots'][root['id']])
                    trace = output/(execution['id']+'_fte6_TRACE.jsonl')
                    trace_proof = compressed(trace)
                    row.update(endpoint_id=tag, evaluation_root_id=root['id'], reset_seed=root['reset_seed'],
                               observer=compressed(observer), trace_file=trace_proof['file'],
                               compressed_trace=trace_proof['compressed'])
                    result['evaluations'].append(row)
                    result['physical_roots'][root['id']] = row['physical_root_sha256']
                    persist()
                    require(row['status'] in ('SUCCESS', 'TIMEOUT', 'ACTION_OUT_OF_ENVELOPE'),
                            'non-valid native policy outcome')
        ledger.guard()
        result['status'] = 'MATCHED_NATIVE_QUALIFICATION_PASS' if spec['mode'] == 'qualification' else 'COMPLETE'
    except Exception as error:
        result['status'] = 'PAUSED' if isinstance(error, WorkStopped) else 'TECHNICAL_UNKNOWN'
        result['failure'] = dict(type=type(error).__name__, message=str(error)[:300])
    finally:
        if env is not None:
            env.close()
        persist()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('spec', 'output', 'env_source', 'scene', 'teacher', 'heads'):
        cli.add_argument(name, type=Path)
    cli.add_argument('deadline', type=float)
    args = cli.parse_args()
    spec = read(args.spec)
    require(spec['execution_enabled'] is True and spec['mode'] in ('qualification','formal'), 'frozen native scope required')
    args.output.mkdir()
    run(spec, args.output, args.env_source, args.scene, args.teacher, args.heads, args.deadline)
