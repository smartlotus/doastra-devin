"""Pure RAM audit of four original student CUTs with frozen teacher-fit probes."""
import argparse
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serving = load_module('student_cut_original_serving', WORKTREE/'research/ab_b/serving.py')
historical = load_module('student_cut_original_visual', HERE.parent/'visual_transport_cpu/analyze_002.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def array_hash(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def sign(value):
    return 1 if value >= .001 else -1 if value <= -.001 else 0


def checked_members(raw, inventory):
    require(proof(raw) == {k: inventory[k] for k in ('bytes', 'sha256')}, 'archive full-byte proof differs')
    expected = {x['path']: x for x in inventory['members']}
    require(len(expected) == len(inventory['members']), 'duplicate frozen member')
    result = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        for member in archive:
            require(member.isfile() and member.name in expected and member.name not in result,
                    'nonregular, unexpected or duplicate archive member')
            pin = expected[member.name]
            require(member.size == pin['bytes'], 'member size differs')
            body = archive.extractfile(member).read()
            require(proof(body) == {k: pin[k] for k in ('bytes', 'sha256')}, 'member proof differs')
            result[member.name] = body
    require(set(result) == set(expected), 'missing archive member')
    return result


def checked_models(result, bindings):
    require(result['schema'] == 'ab-b-historical-visual-transport-v2', 'visual result schema differs')
    selected = result['comparisons']['own_adjacent']
    models = {k: selected[k] for k in ('action_model', 'visual_model')}
    require(sha256(canonical(models)).hexdigest() == bindings['models_sha256'], 'frozen models differ')
    output = {}
    for name, dimension in (('action_model', 9), ('visual_model', 15)):
        model = models[name]
        require(model['training_windows'] == 945 and model['training_roots'] == 24, 'training population differs')
        coef = np.asarray(model['coefficients'], dtype=np.float64)
        require(coef.shape == (dimension, 3) and np.isfinite(coef).all(), 'coefficient shape/value differs')
        output[name] = coef
    return output


def cut_window(members, root, bindings):
    name, t = root['root_id'], root['cut_after_executed_control']
    require(t >= 6 and t % 6 == 0, 'cut is not an H6 boundary')
    events = [json.loads(x) for x in members[name+'_DIAGNOSTIC_TRACE.jsonl'].splitlines()]
    first_branch = next((i for i, x in enumerate(events) if x['kind'] == 'branch'), None)
    require(first_branch is not None, 'missing diagnostic branch boundary')
    original = events[:first_branch]
    states = [x for x in original if x['kind'] in ('reset', 'control')]
    require(len(states) == t+1 and [x['step'] for x in states] == list(range(t+1)), 'original control clock differs')
    require(states[0]['kind'] == 'reset' and all(x['kind'] == 'control' for x in states[1:]), 'reset/control sequence differs')
    require(states[0]['physical_root_sha256'] == root['physical_root_sha256'], 'physical root differs')
    require(all(x['kind'] in ('reset', 'query', 'control') for x in original), 'precut history contains failure/termination')
    for x in states:
        require(np.isfinite(x['dxy_m']) and x['dxy_m'] >= 0, 'invalid progress source')
    require(all(x['success'] is False and x['truncated'] is False for x in states[1:]), 'precut ended early')
    controls = states[-6:]
    past = np.asarray([x['action'] for x in controls], dtype=np.float32)
    lower, upper = np.asarray(bindings['action_bounds_m'], dtype=np.float32)
    require(past.shape == (6, 2) and np.isfinite(past).all() and np.all((past >= lower) & (past <= upper)), 'executed command envelope differs')
    # Trace floats originated as float32.tolist(); reject silent casts of other values.
    require(past.astype(float).tolist() == [x['action'] for x in controls], 'executed commands are not exact float32 values')
    past = past.astype(float)
    action_features = [1., *past[0], *past[-1], *past.mean(axis=0), *(past[3:].mean(axis=0)-past[:3].mean(axis=0))]
    cut_raw = members[name+'_CUT.npz']
    with np.load(io.BytesIO(cut_raw), allow_pickle=False) as packet:
        meta = json.loads(packet['metadata'].item())
        require(meta['schema'] == 'ab-b-so100-native-cut-v1' and meta['binding'] == bindings['source_contract_id']
                and meta['step'] == t and meta['horizon'] == 1000, 'cut metadata/clock differs')
        require(meta['input_sha256'] == states[-1]['observation_sha256'], 'cut input link differs')
        require(packet['mjdata'].dtype == np.uint8 and packet['mjdata'].ndim == 1
                and sha256(packet['mjdata'].tobytes()).hexdigest() == meta['native_sha256'], 'MjData byte proof differs')
        require(packet['integration'].dtype == np.float64 and np.isfinite(packet['integration']).all()
                and array_hash(packet['integration']) == states[-1]['integration_sha256'], 'integration proof differs')
        require(packet['pending'].shape == (0, 2) and packet['pending'].dtype == np.float32, 'cut pending queue differs')
        joints = packet['joints']
        require(joints.shape == (2, 5) and joints.dtype == np.float64 and np.isfinite(joints).all(), 'observed joint input differs')
        cameras = {camera: packet[camera] for camera in serving.CAMERAS}
        require(all(a.shape == (2, 224, 224, 3) and a.dtype == np.uint8 for a in cameras.values()), 'camera shape/dtype differs')
        frames = [dict({camera: a[i] for camera, a in cameras.items()}, **dict(zip(serving.STATE_NAMES, joints[i], strict=True))) for i in range(2)]
        _, identity = serving.prepare_history(*frames, previous_step=t-1, current_step=t)
        require(identity == meta['input_sha256'], 'original RGB/joint input hash differs')
        observations = [{color: historical.centroid(cameras['cam_top'][i], color) for color in ('green', 'yellow')} for i in range(2)]
    reasons = []
    for color in ('green', 'yellow'):
        if not all(x[color]['available'] for x in observations):
            reasons.append(color+'_unavailable')
        elif not .5 <= observations[1][color]['count']/observations[0][color]['count'] <= 2:
            reasons.append(color+'_count_change')
    visual_features = None
    if not reasons:
        g0, g1 = [np.asarray(x['green']['xy']) for x in observations]
        y0, y1 = [np.asarray(x['yellow']['xy']) for x in observations]
        visual_features = (np.concatenate((g1-g0, y0-g0, (y1-g1)-(y0-g0)))/224).tolist()
    return dict(root_id=name, reset_seed=root['reset_seed'], cut=t, image_steps=[t-1, t],
                label_steps=[t-6, t], action_steps=[x['step'] for x in controls],
                historical_plateau_first_control=root['recorded_error_plateau_first_control'],
                original_input_sha256=identity, cut_member=proof(cut_raw),
                action_features=action_features, visual_features=visual_features,
                pixel_observations=observations, abstention_reasons=reasons,
                true_progress_m=states[t-6]['dxy_m']-states[t]['dxy_m'],
                progress_sources_dxy_m=[states[t-6]['dxy_m'], states[t]['dxy_m']],
                displacement_truth=None, memory=None)


def prediction(value, truth):
    return dict(progress_m=value, progress_mm=value*1000, sign=sign(value),
                absolute_error_mm=abs(value-truth)*1000,
                nonneutral_on_true_neutral=sign(truth) == 0 and sign(value) != 0,
                opposite_nonneutral_sign=sign(truth)*sign(value) == -1)


def summarize(rows, field):
    available = [x for x in rows if x[field] is not None]
    neutral = [x for x in available if x['true_sign'] == 0]
    return dict(all_roots_denominator=len(rows), evaluated=len(available), abstentions=len(rows)-len(available),
                coverage=len(available)/len(rows),
                progress_mae_mm=float(np.mean([x[field]['absolute_error_mm'] for x in available])) if available else None,
                true_neutral_evaluated=len(neutral),
                nonneutral_on_true_neutral=sum(x[field]['nonneutral_on_true_neutral'] for x in neutral),
                nonneutral_truth_evaluated=sum(x['true_sign'] != 0 for x in available),
                opposite_nonneutral_signs=sum(x[field]['opposite_nonneutral_sign'] for x in available))


def evaluate_archive(raw: bytes, frozen_contract: dict, original_visual_result: dict):
    """No dataset I/O, fitting, environment construction or neural calls."""
    started = time.monotonic()
    require(len(raw) <= 32*1024**2, 'archive exceeds32MiB admission cap')
    require(frozen_contract['schema'] == 'ab-b-student-visual-transfer-bindings-v1', 'bindings schema differs')
    roots = frozen_contract['roots']
    require(len(roots) == 4 and len({r['root_id'] for r in roots}) == 4, 'all four distinct roots required')
    members = checked_members(raw, frozen_contract['archive'])
    models = checked_models(original_visual_result, frozen_contract)
    rows = []
    for root in roots:
        require(time.monotonic()-started < 60, 'CPU analysis60second boundary reached')
        row = cut_window(members, root, frozen_contract)
        truth = row['true_progress_m']
        row.update(true_progress_mm=truth*1000, true_sign=sign(truth))
        row['action'] = prediction(float(np.asarray(row['action_features']) @ models['action_model'][:, 2]), truth)
        row['visual'] = (prediction(float(np.asarray(row['action_features']+row['visual_features']) @ models['visual_model'][:, 2]), truth)
                         if row['visual_features'] is not None else None)
        rows.append(row)
    require(time.monotonic()-started < 60, 'CPU analysis60second boundary reached')
    paired = [r for r in rows if r['visual'] is not None]
    return dict(schema='ab-b-student-visual-transfer-result-v1', archive=proof(raw),
                bindings_sha256=sha256(canonical(frozen_contract)).hexdigest(),
                models_sha256=frozen_contract['models_sha256'], code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                roots=rows, all_action=summarize(rows, 'action'), visual=summarize(rows, 'visual'),
                elapsed_seconds=time.monotonic()-started, limits=dict(archive_bytes=32*1024**2, analysis_seconds=60),
                paired=dict(all_roots_denominator=4, evaluated=len(paired),
                            action_progress_mae_mm=float(np.mean([r['action']['absolute_error_mm'] for r in paired])) if paired else None,
                            visual_progress_mae_mm=float(np.mean([r['visual']['absolute_error_mm'] for r in paired])) if paired else None),
                interpretation='Four future-selected, already-open development cuts; descriptive transfer check only. No independent confirmation or intervention qualification.',
                new_work=dict(simulation_controls=0, physics_steps=0, teacher_calls=0, neural_forward_calls=0, optimizer_updates=0, model_fits=0, network_calls=0))


def load_inputs(project_root):
    bindings = json.loads((HERE/'SOURCE_BINDINGS_002.json').read_bytes())
    for pin in bindings['pins']:
        require(proof((Path(project_root)/pin['path']).read_bytes()) == {k: pin[k] for k in ('bytes', 'sha256')}, 'bound input source differs: '+pin['path'])
    scene = ET.fromstring((Path(project_root)/bindings['target_identity']['human_env_path']).read_bytes())
    for body, site in (('T_block', 'T_block_anchor'), ('T_sign', 'T_sign_anchor')):
        bodies = scene.findall(".//body[@name='"+body+"']")
        require(len(bodies) == 1, 'target body identity ambiguous')
        sites = bodies[0].findall("./site[@name='"+site+"']")
        require(len(sites) == 1 and sites[0].get('pos', '').split() == ['0', '0', '0'], 'anchor differs from body origin')
    result = json.loads((HERE.parent/'visual_transport_cpu/RESULT_002.json').read_bytes())
    return bindings, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project_root', type=Path)
    parser.add_argument('archive', help='Local original tar path, or - for binary stdin')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    bindings, result = load_inputs(args.project_root)
    raw = sys.stdin.buffer.read() if args.archive == '-' else Path(args.archive).read_bytes()
    answer = evaluate_archive(raw, bindings, result)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(answer, stream, indent=2, allow_nan=False)
        stream.write('\n')
