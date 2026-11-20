"""Calculate fixed first contact-gap windows in an accepted native CPU summary."""

import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile


HERE = Path(__file__).resolve().parent
ARCHIVE_SHA = 'f9008074ba013a27b64a1ef59f500fd3b21134be21e593f911c424aed1891395'
CONTRACT = '079ec3cf973a3c8ff439dbd2177e699decfd2e4e706a95ce5d379bf74e69dacb'
ENDPOINTS = ('parent-s1', 'candidate-s1', 'parent-s2', 'candidate-s2')
ROOTS = tuple(f'ncal-r{i:02d}' for i in range(1, 7))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(body):
    return sha256(body).hexdigest()


def load(runtime):
    shard = runtime / 'shard_01'
    receipt = json.loads((shard / 'ARCHIVE_ACCEPTANCE.json').read_bytes())
    compact_body = (shard / 'drive_relay' / 'AB_B_B02A_RESULT.json').read_bytes()
    compact = json.loads(compact_body)
    archive = compact['archive']
    up = receipt['uploaded']
    require(receipt['compute']['kernel_id'] == 144913628 and receipt['compute']['version'] == 1 and
            compact['contract_id'] == receipt['contract_id'] == CONTRACT, 'wrong original CPU Save')
    require(receipt['compact_result'] == {'bytes': len(compact_body), 'sha256': digest(compact_body)}, 'wrong compact body')
    require(receipt['provider_readback'] == 'FULL_BYTE_SHA256_PASS' and up['sha256'] == archive['sha256'] == ARCHIVE_SHA and
            up['bytes'] == archive['bytes'] == 2099200 and up['file_id'] == '11m_tTcPDTL5rScefNW5GGi3DRg_TMCyZ',
            'wrong original Drive receipt')
    process = subprocess.run(['rclone', 'cat', '--contimeout', '15s', '--timeout', '45s', '--retries', '1',
                              'gdrive:doastra-ab-b-20261110/' + up['name']], capture_output=True, timeout=90, check=True)
    require(len(process.stdout) == up['bytes'] and digest(process.stdout) == ARCHIVE_SHA, 'original archive bytes differ')
    inventory = {r['path']: r for r in archive['members']}
    members = {}
    with tarfile.open(fileobj=io.BytesIO(process.stdout), mode='r:') as tar:
        for item in tar:
            require(item.isfile() and item.name in inventory and item.name not in members, 'unexpected archive member')
            b = tar.extractfile(item).read()
            expected = inventory[item.name]
            require(len(b) == expected['bytes'] and digest(b) == expected['sha256'], 'archive member differs')
            members[item.name] = b
    require(len(members) == 26 and members.keys() == inventory.keys(), 'archive inventory differs')
    require(json.loads(members['TERMINAL.json']) == {k: v for k, v in compact.items() if k != 'archive'},
            'archived terminal differs')
    accepted = json.loads((runtime / 'BEHAVIOR_AUDIT.json').read_bytes())
    old_cells = {(r['endpoint_id'], r['evaluation_root_id']): r for r in accepted['rows']}
    cells = {}
    for pointer in compact['rows']:
        member_bytes = members[pointer['file']]
        result = json.loads(member_bytes)
        key = (result['endpoint_id'], result['evaluation_root_id'])
        require(key not in cells and all(result[k] == v for k, v in pointer.items() if k != 'file'), 'invalid cell pointer')
        require(all(result[k] == old_cells[key][k] for k in ('physical_root_sha256', 'controls', 'states', 'original_status',
                    'sampled_robot_block_contact')), 'published native audit differs')
        timeline = result['timeline']
        names = result['timeline_columns']
        require(len(timeline) == result['states'] == result['controls'] + 1 == result['read_only_integration_links'],
                'invalid clock count')
        require(names[0] == 'time_seconds' and all(len(r) == len(names) and all(math.isfinite(x) for x in r) for r in timeline)
                and all(a[0] < b[0] for a, b in zip(timeline, timeline[1:])), 'invalid CPU timeline')
        pair = names.index('robot_block_contact_pair_count')
        require(all(row[pair] >= 0 and int(row[pair]) == row[pair] for row in timeline), 'invalid contact pair count')
        positive = [i for i, row in enumerate(timeline) if i and row[pair] > 0]
        archived = result['sampled_robot_block_contact']['runs_inclusive']
        require(positive == [k for first, last in archived for k in range(first, last + 1)], 'contact chronology differs')
        jaw_columns = [names.index(n) for n in ('fixed_jaw_block_origin_xy_mm', 'moving_jaw_block_origin_xy_mm')]
        xy_columns = [names.index(n) for n in ('block_dx_mm', 'block_dy_mm')]
        cells[key] = {'source_member': pointer['file'], 'source_member_sha256': digest(member_bytes),
                      'distance': [min(row[i] for i in jaw_columns) for row in timeline],
                      'block_xy': [tuple(row[i] for i in xy_columns) for row in timeline], 'contacts': positive,
                      **{k: result[k] for k in ('physical_root_sha256', 'original_status', 'controls')}}
    require(set(cells) == set(old_cells) == {(e, r) for e in ENDPOINTS for r in ROOTS}, 'invalid accepted episode roster')
    root_digests = [{cells[e, r]['physical_root_sha256'] for e in ENDPOINTS} for r in ROOTS]
    require(all(len(s) == 1 for s in root_digests) and len(set.union(*root_digests)) == 6, 'invalid physical root pairing')
    return cells, {'source_archive': up, 'archive_members_verified': len(members), 'compact_sha256': digest(compact_body),
                   'source_compute': receipt['compute'], 'source_contract': CONTRACT}


def describe_window(cell, t, horizon, cutoff):
    end = min(cell['controls'], t + horizon)
    clocks = range(t + 1, end + 1)
    d = cell['distance']
    pos = {k for k in cell['contacts'] if t < k <= end}
    near = {k for k in clocks if d[k] <= cutoff}
    first_return = min(pos, default=None)
    if pos:
        label = 'RETURN'
    elif len(clocks) < horizon:
        label = 'COMPETING_SUCCESS' if cell['original_status'] == 'SUCCESS' else 'RIGHT_CENSORED'
    else:
        label = 'NEAR_NO_SAMPLED_RETURN' if near else 'FAR_NO_SAMPLED_RETURN'
    first_min = min(clocks, key=d.__getitem__, default=None)
    xy = cell['block_xy'][t:end + 1]
    return {'classification': label, 'evaluated_controls': len(clocks), 'end': end, 'first_return': first_return,
            'first_return_distance_mm': d[first_return] if first_return is not None else None,
            'first_near': min(near, default=None), 'minimum_distance_clock': first_min,
            'minimum_distance_mm': d[first_min] if first_min is not None else None,
            'distance_at_window_end_mm': d[end] if clocks else None,
            'near_noncontact_samples': len(near - pos), 'near_samples': len(near), 'contact_samples': len(pos),
            'far_contact_negative_control_samples': len(pos - near),
            'block_net_mm': math.dist(xy[0], xy[-1]),
            'block_sampled_path_mm': math.fsum(math.dist(a, b) for a, b in zip(xy, xy[1:]))}


def episode(cells, endpoint, root):
    cell = cells[endpoint, root]
    contacts = cell['contacts']
    other_contact_d = sorted(cells[endpoint, r]['distance'][c] for r in ROOTS if r != root
                             for c in cells[endpoint, r]['contacts'])
    require(other_contact_d, 'near proxy lacks out-of-root calibration')
    cutoff = other_contact_d[math.ceil(.9 * len(other_contact_d)) - 1]
    next_observed = contacts[1:] + [cell['controls'] + 1] if contacts else []
    prior = next((a for a, b in zip(contacts, next_observed) if b - a > 6), None)
    row = {k: cell[k] for k in ('physical_root_sha256', 'original_status', 'controls', 'source_member', 'source_member_sha256')}
    row.update(endpoint=endpoint, physical_root=root, near_proxy_cutoff_mm=cutoff, calibration_samples_on_other_roots=len(other_contact_d),
               first_sampled_contact=contacts[0] if contacts else None, trigger=prior + 6 if prior is not None else None)
    if prior is None:
        row['classification_120'] = 'NO_TRIGGER_AFTER_CONTACT' if contacts else 'NEVER_SAMPLED_CONTACT'
    else:
        t = prior + 6
        row.update(last_contact_at_trigger=prior, distance_at_last_contact_mm=cell['distance'][prior],
                   distance_at_trigger_mm=cell['distance'][t], window_30=describe_window(cell, t, 30, cutoff),
                   window_120=describe_window(cell, t, 120, cutoff))
        row['classification_120'] = row['window_120']['classification']
    return row


def run(runtime, output):
    cells, source = load(runtime)
    rows = [episode(cells, e, r) for e in ENDPOINTS for r in ROOTS]
    classes = Counter(row['classification_120'] for row in rows)
    result = {'schema': 'ab-b-archived-reacquisition-cpu-v1', **source,
              'frozen_rules_sha256': digest((HERE / 'RULES_001.md').read_bytes()), 'code_sha256': digest(Path(__file__).read_bytes()),
              'analysis_units': {'cells': 24, 'physical_roots': 6, 'horizon_primary_controls': 120, 'contact_gap_controls': 6},
              'counts_120': dict(classes), 'endpoint_counts_120': {e: dict(Counter(row['classification_120']
                   for row in rows if row['endpoint'] == e)) for e in ENDPOINTS},
              'first_window_by_root': {r: {row['endpoint']: row['classification_120'] for row in rows if row['physical_root'] == r}
                                       for r in ROOTS},
              'zero_new_work': {'provider_mutations': 0, 'native_controls': 0, 'teacher_calls': 0, 'model_calls': 0, 'training_updates': 0},
              'rows': rows}
    with output.open('x', encoding='utf-8', newline='\n') as destination:
        json.dump(result, destination, indent=2, allow_nan=False)
        destination.write('\n')
    print(dict(classes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime', type=Path)
    parser.add_argument('output', type=Path)
    opts = parser.parse_args()
    run(opts.runtime, opts.output)
