"""Check fixed equal-radius SO100 proposals using archived commands only."""

import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'B02a'))
sys.path.insert(0, str(HERE.parents[3] / 'research' / 'ab_b'))
from analyze_student_state import archive_members, require, verify_cut
from serving import CAMERAS, STATE_NAMES, prepare_history


CONTRACT_ID = '719a61bdda7e91cae410911e37113521b3cc3aaa5e31d23b6f394b37b90e2f30'
ARCHIVE_SHA256 = 'a84f1e04d1a1683a2ef72f1ce6e2d7263056505eb2362045f8864d2e4ad88e97'
ARCHIVE_ID = '1azcEyxPHQM0kjkCLzvF-g1mk3mQkdy1D'
ROSTER = {'b02ag-r02': 234, 'b02ag-r19': 120, 'b02ag-r20': 120, 'b02ag-r21': 534}
BOUNDS = [[0.075, -0.17], [0.39, 0.17]]
RADIUS_M = 0.005
MIN_NET_M = 0.001
MIN_NET_TO_PATH = 0.5
TOLERANCE_M = 1e-7


def digest(data):
    return sha256(data).hexdigest()


def block(values):
    array = np.asarray(values, dtype='<f4')
    require(array.shape == (6, 2) and np.isfinite(array).all(), 'invalid H6')
    return array


def checked_query(event, controls, cut_control):
    action = block(event['raw'])
    executed = block([row['action'] for row in controls])
    require(event['eligible_lanes'] == 6 and event['observation_sha256'] == cut_control['observation_sha256'],
            'unexpected H6 lane eligibility or query input')
    require(event['raw_sha256'] == event['served_sha256'] == digest(action.tobytes()), 'FTE H6 digest differs')
    require(action.tobytes() == executed.tobytes(), 'executed lane bytes differ from the served H6')
    require(all([float(x) for x in lane] == row['action'] for lane, row in zip(executed, controls)),
            'archived control does not contain exact float32 coordinates')
    return action


def check_root(root, reference, members, receipt_row):
    name = root['root_id']
    cut = ROSTER[name]
    trace = members[f'{name}_DIAGNOSTIC_TRACE.jsonl']
    packet_bytes = members[f'{name}_CUT.npz']
    require(json.loads(members[f'{name}_DIAGNOSTIC.json']) == receipt_row, 'root receipt differs')
    require(receipt_row['fte_replay_status'] == 'EXACT_ARCHIVED_REPLAY' and digest(trace) == receipt_row['trace_sha256'],
            'FTE trace proof differs')
    rows = [json.loads(line) for line in trace.splitlines()]
    terminal = next(i for i, row in enumerate(rows) if row['kind'] == 'terminal' and row['arm'] == 'fte6')
    original = rows[:terminal + 1]
    controls = [row for row in original if row['kind'] == 'control']
    query_rows = [row for row in original if row['kind'] == 'query']
    queries = {str(row['step']): row for row in query_rows}
    branches = [row for row in original if row['kind'] == 'branch']
    require(original[0] == reference['reset'] and controls == reference['controls'], 'original control replay differs')
    require(original[0]['physical_root_sha256'] == root['physical_root_sha256'], 'physical root differs')
    require(list(range(1, 1001)) == [row['step'] for row in controls], 'original control clocks differ')
    query_proof = reference['queries']
    require(len(queries) == len(query_rows) and queries.keys() == query_proof.keys(), 'original query clocks differ')
    require(all({key: queries[clock][key] for key in proof} == proof for clock, proof in query_proof.items()),
            'original query proof differs')
    require(len(branches) == 1 and branches[0]['cut_sha256'] == digest(packet_bytes) == receipt_row['cut_sha256'],
            'cut digest differs')
    require(branches[0]['input_sha256'] == controls[cut - 1]['observation_sha256'], 'restored branch input differs')
    verify_cut(packet_bytes, root, CONTRACT_ID, controls[cut - 1])
    with np.load(io.BytesIO(packet_bytes), allow_pickle=False) as packet:
        frames = [{name: packet[name][i] for name in CAMERAS} |
                  dict(zip(STATE_NAMES, packet['joints'][i], strict=True)) for i in range(2)]
        _, input_digest = prepare_history(*frames, previous_step=cut - 1, current_step=cut)
    require(input_digest == controls[cut - 1]['observation_sha256'], 'input digest differs from actual cut arrays')

    previous_query = queries[str(cut - 6)]
    at_cut_query = queries[str(cut)]
    previous_rows = controls[cut - 6:cut]
    at_cut_rows = controls[cut:cut + 6]
    previous = checked_query(previous_query, previous_rows, controls[cut - 7])
    original_block = checked_query(at_cut_query, at_cut_rows, controls[cut - 1])
    result = geometry(previous, original_block)
    return {
        'root_id': name, 'physical_root_sha256': root['physical_root_sha256'], 'cut': cut,
        'trace_sha256': digest(trace), 'cut_sha256': digest(packet_bytes), 'cut_observation_sha256': input_digest,
        'cut_integration_sha256': controls[cut - 1]['integration_sha256'],
        'past_control_clocks': [row['step'] for row in previous_rows],
        'original_h6_control_clocks_verified': [row['step'] for row in at_cut_rows],
        'past_query_raw_sha256': previous_query['raw_sha256'], 'past_query_served_sha256': previous_query['served_sha256'],
        'original_query_raw_sha256': at_cut_query['raw_sha256'], 'original_query_served_sha256': at_cut_query['served_sha256'],
        'past_executed_xy_m': previous.tolist(), **result,
    }


def geometry(previous, original):
    previous = previous.astype(np.float64)
    baseline = original.astype(np.float64)
    lower, upper = np.asarray(BOUNDS)
    net = previous[-1] - previous[0]
    net_m = float(np.linalg.norm(net))
    path_m = float(np.linalg.norm(np.diff(previous, axis=0), axis=1).sum())
    coherence = net_m / path_m if path_m > 0 else 0.0
    candidates = {'original': (original, 0.0, np.zeros(2))}
    reasons = []
    direction = None
    if net_m < MIN_NET_M or coherence < MIN_NET_TO_PATH:
        reasons.append('PAST_DIRECTION_UNAVAILABLE')
    else:
        direction = net / net_m
        offset = RADIUS_M * direction
        spatial = np.broadcast_to(offset, original.shape)
        temporal = spatial * np.array([1, 1, 1, -1, -1, -1])[:, None]
        for name, displacement, mean in [('spatial_plus', spatial, offset), ('spatial_minus', -spatial, -offset),
                                         ('temporal_plus', temporal, np.zeros(2)), ('temporal_minus', -temporal, np.zeros(2))]:
            candidates[name] = (block(baseline + displacement), RADIUS_M, mean)

    measurements = {}
    for name, (candidate, expected_radius, expected_mean) in candidates.items():
        delta = candidate.astype(np.float64) - baseline
        rms_m = float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
        lane_m = np.linalg.norm(delta, axis=1)
        mean = delta.mean(axis=0)
        require(abs(rms_m - expected_radius) <= TOLERANCE_M and
                np.max(np.abs(lane_m - expected_radius)) <= TOLERANCE_M and
                np.linalg.norm(mean - expected_mean) <= TOLERANCE_M, f'{name} does not preserve frozen geometry')
        lower_margin = (candidate - lower).min(axis=0)
        upper_margin = (upper - candidate).min(axis=0)
        legal = bool(np.min(lower_margin) >= 0 and np.min(upper_margin) >= 0)
        if not legal:
            reasons.append(f'OUT_OF_ENVELOPE:{name}')
        measurements[name] = {'xy_m': candidate.tolist(), 'float32_sha256': digest(candidate.tobytes()),
                              'rms_displacement_m': rms_m, 'lane_displacements_m': lane_m.tolist(),
                              'mean_displacement_xy_m': mean.tolist(), 'minimum_lower_margin_xy_m': lower_margin.tolist(),
                              'minimum_upper_margin_xy_m': upper_margin.tolist(), 'legal': legal}
    require(measurements['original']['float32_sha256'] == digest(original.tobytes()), 'original block changed')
    return {'status': 'GEOMETRY_REJECTED' if reasons else 'GEOMETRY_ELIGIBLE', 'reasons': reasons,
            'past_net_displacement_m': net_m, 'past_path_length_m': path_m, 'net_to_path_ratio': coherence,
            'unit_direction_xy': direction.tolist() if direction is not None else None, 'blocks': measurements}


def main(runtime, output):
    spec = json.loads((runtime / 'CONTRACT_FROZEN.json').read_bytes())
    shard = runtime / 'shard_01'
    receipt = json.loads((shard / 'ARCHIVE_ACCEPTANCE.json').read_bytes())
    body = (shard / 'drive_relay' / 'AB_B_B02A_RESULT.json').read_bytes()
    require(receipt['compact_result'] == {'bytes': len(body), 'sha256': digest(body)}, 'compact result proof differs')
    compact = json.loads(body)
    require(spec['contract_id'] == receipt['contract_id'] == compact['contract_id'] == CONTRACT_ID, 'wrong contract')
    require(receipt['compute']['kernel_id'] == 144438237 and receipt['compute']['version'] == 1, 'wrong original Save')
    require(receipt['uploaded']['sha256'] == ARCHIVE_SHA256 and receipt['uploaded']['file_id'] == ARCHIVE_ID and
            receipt['uploaded']['bytes'] == 25047040 and len(compact['archive']['members']) == 15, 'wrong original archive')
    require({root['root_id']: root['cut_after_executed_control'] for root in spec['roots']} == ROSTER and
            len(spec['roots']) == len(ROSTER) and spec['action_bounds_m'] == BOUNDS, 'wrong roots or native envelope')
    reference_bytes = zlib.decompress(base64.b64decode(spec['reference_rows_zlib_base64'], validate=True))
    require(digest(reference_bytes) == spec['reference_rows_sha256'], 'original FTE reference digest differs')
    references = json.loads(reference_bytes)
    members = archive_members(receipt, compact)
    root_rows = {row['root_id']: row for row in compact['episodes']}
    rows = [check_root(root, references[root['root_id']], members, root_rows[root['root_id']]) for root in spec['roots']]
    result = {
        'schema': 'ab-b-h-b1r-cpu-geometry-v1', 'contract_id': CONTRACT_ID, 'source_save': '144438237 v1',
        'archive_sha256': ARCHIVE_SHA256, 'archive_bytes': receipt['uploaded']['bytes'], 'archive_members_verified': len(members),
        'rules_sha256': digest((HERE / 'RULES_001.md').read_bytes()), 'code_sha256': digest(Path(__file__).read_bytes()),
        'reference_rows_sha256': digest(reference_bytes), 'seed_roster': ROSTER, 'bounds_m': BOUNDS, 'rms_radius_m': RADIUS_M,
        'minimum_direction_net_m': MIN_NET_M, 'minimum_direction_net_to_path_ratio': MIN_NET_TO_PATH,
        'float32_geometry_tolerance_m': TOLERANCE_M, 'roots': rows,
        'geometry_eligible': sum(row['status'] == 'GEOMETRY_ELIGIBLE' for row in rows),
        'work': {'drive_archive_readbacks': 1, 'new_native_controls': 0, 'new_substeps': 0, 'new_model_calls': 0,
                 'new_teacher_calls': 0, 'new_updates': 0, 'new_outcome_labels': 0, 'provider_mutations': 0},
    }
    with output.open('x', encoding='utf-8', newline='\n') as destination:
        json.dump(result, destination, indent=2, allow_nan=False)
        destination.write('\n')
    print(f"{result['geometry_eligible']}/{len(rows)} opened cuts pass the geometry check")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.runtime, args.output)
