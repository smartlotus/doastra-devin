"""Check ACT/B historical pose assignments in the original NumPy CPU runtime."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def sha(body):
    return hashlib.sha256(body).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def worker(site, work, pins):
    sys.path.insert(0, str(site))
    import numpy as np
    require(Path(np.__file__).resolve().is_relative_to(site.resolve()) and np.__version__ == '2.2.6',
            'Original NumPy wheel required')
    sys.path.insert(0, str(work))
    import frozen_rng_cpu as frozen
    from reset_configuration_cpu import projection, TOLERANCES

    def parent(name):
        item = pins[name]
        path = frozen.exact_file(item['file']['name'], item['file'], item['run_id'])
        return json.loads(path.read_bytes())

    source = parent('rng_parent')
    act = parent('act_parent')
    require(act['status'] == 'ACT046_EXACT_RESET_SOURCE_VERIFIED'
            and act['scene_sha256'] == pins['scene_sha256']
            and source['selected']['numpy']['version'] == '2.2.6', 'ACT / qualified RNG context differs')
    xml = source['scene_xml']
    require(sha(xml.encode()) == pins['scene_sha256'], 'Original source scene differs')
    namespace = dict(np=np)
    tree = ast.parse(act['world_reset'])
    require(len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
            and tree.body[0].name == 'reset', 'Original WorldA reset method required')
    exec(compile(tree, 'frozen_world_a_reset_pose_layer', 'exec'), namespace)
    original_reset = namespace['reset']
    rows = []
    max_pose_error = 0.0
    min_shift_distance = float('inf')
    for seed in pins['act_roots']:
        base = projection(seed, xml)
        for condition, delta in pins['act_conditions'].items():
            charges = []
            data = SimpleNamespace(qpos=projection(0, xml)['qpos'].copy())
            positions = np.asarray([base['target_body_position']], dtype=np.float64)
            model = SimpleNamespace(body_pos=positions.copy(), body_quat=np.array([[1., 0., 0., 0.]]))
            keyframe = projection(0, xml)['qpos'].copy()

            def keyframe_reset(model_arg, data_arg, key):
                require(model_arg is model and data_arg is data and key == 0, 'Unexpected source keyframe')
                data_arg.qpos[:] = keyframe

            fake = SimpleNamespace(live=data, model=model, block_q=6, goal=0,
                home=positions[0, :2].copy(), initial_body_pos=positions.copy(),
                initial_body_quat=model.body_quat.copy(), ledger=SimpleNamespace(charge=charges.append),
                mj=SimpleNamespace(mj_resetDataKeyframe=keyframe_reset, mj_forward=lambda *_: None),
                record=lambda _: None)
            original_reset(fake, seed, delta)
            expected_target = base['target_body_position'].copy()
            expected_target[:2] += delta
            error = max(float(np.max(np.abs(data.qpos - base['qpos']))),
                        float(np.max(np.abs(model.body_pos[0] - expected_target))))
            require(charges == ['scientific_reset', 'forward_calls'] and error <= 1e-12,
                    'ACT source pose assignment differs from A projection')
            max_pose_error = max(max_pose_error, error)
            separation = float(np.max(np.abs(model.body_pos[0] - base['target_body_position'])))
            if condition == 'target_x_p030':
                require(separation > TOLERANCES['target_position_m'], 'Shift target overlaps the A home target')
                min_shift_distance = min(min_shift_distance, separation)
            rows.append(dict(pool='ACT', reset_seed=seed, condition=condition,
                             configuration=dict(qpos=data.qpos.tolist(), target_body_position=model.body_pos[0].tolist())))
    for root in pins['b_roots']:
        values = projection(root['reset_seed'], xml)
        rows.append(dict(pool='B6', reset_seed=root['reset_seed'], condition='home',
                         configuration={key: value.tolist() for key, value in values.items()}))
    require(len(rows) == 102, 'All 96 ACT conditions and six B home projections required')
    table = dict(schema='historical-pose-assignment-witness-v1', rows=rows,
                 role='SOURCE_SUPPORTED_PROJECTIONS_NOT_EXECUTED_EPISODES', automatic_replay=False)
    body = json.dumps(table, separators=(',', ':'), allow_nan=False).encode()
    (work / 'HISTORICAL_POSES.json').write_bytes(body)
    return dict(status='ACT_B_HISTORICAL_POSE_ASSIGNMENT_PASS', act_families=48, act_condition_rows=96,
                b_home_rows=6, max_pose_error=max_pose_error, minimum_shift_target_separation_m=min_shift_distance,
                target_collision_tolerance_m=TOLERANCES['target_position_m'], numpy_version=np.__version__,
                actual_simulator_executed=False, catalog_updated=False, inputs_pinned=False,
                unknown_units=pins['unknown_units'], full_table=dict(name='HISTORICAL_POSES.json', bytes=len(body), sha256=sha(body)),
                native_calls=0, model_loads=0, policy_queries=0, optimizer_updates=0, new_Y_labels=0,
                automatic_replay=False)


def run(work, pins, deadline):
    import frozen_rng_cpu as frozen
    require(Path.cwd().resolve() == Path('/kaggle/working'), 'Cloud working directory required')
    manifest = frozen.exact_file('manifest.json', pins['training_manifest'])
    rows = json.loads(manifest.read_bytes())['assets']
    asset, = [row for row in rows if row['relative_path'] == pins['numpy_asset']['path']]
    wheel = manifest.parent / asset['relative_path']
    body = wheel.read_bytes()
    require(sha(body) == pins['numpy_asset']['sha256'] == asset['sha256']
            and len(body) == pins['numpy_asset']['bytes'] == asset['size_bytes'], 'Original NumPy bytes differ')
    with tempfile.TemporaryDirectory(prefix='historical-pose-numpy-') as directory:
        site = Path(directory) / 'site'
        site.mkdir()
        frozen.unpack_numpy(body, site)
        result = subprocess.run([sys.executable, '-I', '-B', str(work / 'historical_projection_cpu.py'),
                                 '--worker', str(site), str(work)], capture_output=True,
                                timeout=max(1, min(100, deadline - time.monotonic())))
        require(result.returncode == 0, 'Isolated pose assignment check failed: ' + result.stderr.decode(errors='replace')[-450:])
    return json.loads((work / 'HISTORICAL_POSE_AUDIT.json').read_bytes())


if __name__ == '__main__':
    require(sys.argv[1] == '--worker', 'Explicit isolated worker entry required')
    site, work = map(Path, sys.argv[2:])
    result = worker(site, work, json.loads((work / 'INPUTS.json').read_bytes()))
    (work / 'HISTORICAL_POSE_AUDIT.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf8')
