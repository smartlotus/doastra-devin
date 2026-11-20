"""Check source chronology and same-frame historical simulator fields without fitting."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256, file_digest
import ast
import json
from pathlib import Path
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MANIFEST = ROOT / '.runtime/ops_ab_b_b02a/reports/ab_b/B02a/BOTTLENECK_INPUT_BYTES_001.json'
REVISIONS = ('6d039a74d5172f6ad8fa0a6b88a678ab777cf7a6', '0f3f3962903178eb2099cb82009ca54bc62718ba')
FIELDS = ('block_xy', 'target_xy', 'block_yaw', 'target_yaw', 'ee_xy', 'dxy', 'signed_yaw_deg', 'yaw_error_deg', 't', 'action_xy')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def node_hash(node):
    return sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def source_witness():
    files, selected = {}, {}
    for label, revision in [('before_collection', REVISIONS[0]), ('after_collection', REVISIONS[1]), ('current', None)]:
        sources = {}
        for relative in ('research/skill_recovery/teacher_rollouts.py', 'src/spatial/backend.py'):
            raw = ((ROOT / relative).read_bytes() if revision is None else subprocess.check_output(
                ['git', '-C', str(ROOT), 'show', revision + ':' + relative]))
            sources[relative] = raw
        collect_tree = ast.parse(sources['research/skill_recovery/teacher_rollouts.py'])
        collect = next(n for n in collect_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'collect')
        loop = [n for n in ast.walk(collect) if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
                and n.target.id == 'step']
        require(len(loop) == 1, 'collector step loop is ambiguous')
        backend = next(n for n in ast.parse(sources['src/spatial/backend.py']).body
                       if isinstance(n, ast.ClassDef) and n.name == 'RealBackend')
        funcs = {n.name: n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name in ('truth', 'action')}
        require(set(funcs) == {'truth', 'action'}, 'truth/action source absent')
        selected[label] = dict(collector_recording_loop=node_hash(loop[0]), **{name: node_hash(n) for name, n in funcs.items()})
        files[label] = dict(revision=revision, files={name: proof(raw) for name, raw in sources.items()})
    require(selected['before_collection'] == selected['after_collection'] == selected['current'],
            'historical state recording semantics changed')
    return dict(source_files=files, relevant_ast=selected['before_collection'], source_semantics_unchanged=True,
                units=dict(xy='meters in native world XY', yaw='radians; atan2(xmat[3],xmat[0])'),
                points=dict(block='T_block body origin', target='sign_body/T_sign body origin', ee='Fixed_Jaw body origin'),
                clock='observation, action, qpos and truth appended before env.step(action); final extra observation retained',
                limitation='Source history and data invariants support the schema. A complete immutable original executable/runtime manifest is not claimed.')


def run():
    started = time.monotonic()
    source = source_witness()
    manifest_raw = MANIFEST.read_bytes()
    manifest = json.loads(manifest_raw)
    require(len(manifest['episodes']) == 28, '28original ancestors required')
    rows, ranges = [], {name: [] for name in FIELDS if name not in ('t', 'action_xy')}
    partitions = Counter()
    for episode in manifest['episodes']:
        require(time.monotonic()-started < 60, 'source audit deadline reached')
        path = ROOT / episode['relative_material'] / 'episode.npz'
        with path.open('rb') as stream:
            digest = file_digest(stream, 'sha256').hexdigest()
        require(dict(bytes=path.stat().st_size, sha256=digest) == episode['source_episode'], 'complete source episode differs')
        with np.load(path, allow_pickle=False) as arrays:
            missing = set(FIELDS)-set(arrays.files)
            require(not missing, 'missing original state fields: ' + ','.join(sorted(missing)))
            data = {name: arrays[name] for name in FIELDS}
        n = episode['steps']
        require(sum(value.nbytes for value in data.values()) <= 32*1024**2, 'active field-array cap exceeded')
        for name, array in data.items():
            shape = (n+1, 2) if name in ('block_xy', 'target_xy', 'ee_xy', 'action_xy') else (n+1,)
            dtype = np.float64 if name == 't' else np.float32
            require(array.shape == shape and array.dtype == dtype and np.isfinite(array).all(), 'state shape/dtype/values differ: ' + name)
        require(np.array_equal(data['t'], np.arange(n+1)*.1), 'source time array differs')
        require(np.array_equal(data['action_xy'][-1], data['action_xy'][-2]), 'terminal pseudo-action differs')
        geometric = np.linalg.norm(data['block_xy'].astype(np.float64)-data['target_xy'], axis=1)
        distance_error = float(np.abs(geometric-data['dxy']).max())
        difference = data['block_yaw'].astype(np.float64)-data['target_yaw']
        signed = np.degrees(np.arctan2(np.sin(difference), np.cos(difference)))
        cyclic_delta = np.radians(signed-data['signed_yaw_deg'])
        signed_error = float(np.abs(np.degrees(np.arctan2(np.sin(cyclic_delta), np.cos(cyclic_delta)))).max())
        yaw_error = float(np.abs(np.abs(signed)-data['yaw_error_deg']).max())
        require(distance_error <= 1e-7 and signed_error <= 3e-5 and yaw_error <= 3e-5, 'stored planar error or radians semantics differ')
        cache = ROOT / episode['feature_cache']['path']
        require(proof(cache.read_bytes()) == {key: episode['feature_cache'][key] for key in ('bytes', 'sha256')}, 'original cache differs')
        with np.load(cache, allow_pickle=False) as cached:
            anchors, labels = cached['anchors'], cached['labels']
            require(np.array_equal(anchors, np.arange(0, episode['h6_windows']*6, 6)), 'original anchors differ')
            future = data['action_xy'][:episode['h6_windows']*6].reshape(-1, 6, 2)
            require(np.array_equal(labels, future) and sha256(future.tobytes()).hexdigest() == episode['executed_h6_label_sha256'],
                    'original future-action label differs')
        selected = {name: proof(np.ascontiguousarray(data[name][anchors]).tobytes())
                    for name in ('block_xy', 'target_xy', 'block_yaw', 'target_yaw', 'ee_xy')}
        target_motion = float(np.linalg.norm(data['target_xy'].astype(np.float64)-data['target_xy'][0], axis=1).max())
        target_yaw_motion = float(np.abs(data['target_yaw'].astype(np.float64)-data['target_yaw'][0]).max())
        rows.append(dict(ancestor=episode['ancestor'], partition=episode['partition'], reset_seed=episode['reset_seed'],
                         states=n+1, windows=len(anchors), source_episode=episode['source_episode'],
                         max_distance_consistency_error_m=distance_error, max_signed_yaw_consistency_error_deg=signed_error,
                         max_abs_yaw_consistency_error_deg=yaw_error, target_max_displacement_m=target_motion,
                         target_max_yaw_change_rad=target_yaw_motion, decision_anchor_fields=selected,
                         all_fields_present=True, all_values_finite=True, same_decision_anchor=True))
        partitions[episode['partition']] += len(anchors)
        for name in ranges:
            ranges[name].append([float(data[name].min()), float(data[name].max())])
    require(partitions == dict(train=945, validation=223), 'original24/4partition differs')
    result = dict(schema='ab-b-privileged-state-source-audit-v1', status='SAME_CLOCK_DIAGNOSTIC_STATE_FIELDS_SUPPORTED',
                  observed_utc=datetime.now(timezone.utc).isoformat(), manifest=proof(manifest_raw), source=source,
                  rules=proof((HERE / 'RULES_001.md').read_bytes()), code=proof(Path(__file__).read_bytes()),
                  roots=rows, partitions=dict(partitions), source_states=sum(row['states'] for row in rows),
                  value_ranges={name: [min(row[0] for row in values), max(row[1] for row in values)] for name, values in ranges.items()},
                  max_distance_consistency_error_m=max(row['max_distance_consistency_error_m'] for row in rows),
                  max_signed_yaw_consistency_error_deg=max(row['max_signed_yaw_consistency_error_deg'] for row in rows),
                  max_abs_yaw_consistency_error_deg=max(row['max_abs_yaw_consistency_error_deg'] for row in rows),
                  deployment_information_admitted=False, training_launched=False, RGB_expanded=False,
                  elapsed_seconds=time.monotonic()-started,
                  new_work=dict(model_calls=0, optimizer_updates=0, fits=0, controls=0, physics_steps=0, teacher_calls=0))
    require(result['elapsed_seconds'] < 60, 'source audit deadline exceeded')
    with (HERE / 'AUDIT_001.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('roots', 'source', 'value_ranges')}))


if __name__ == '__main__':
    run()
