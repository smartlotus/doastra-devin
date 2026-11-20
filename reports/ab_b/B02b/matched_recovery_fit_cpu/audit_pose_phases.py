"""Read the archived native position/yaw transitions without rerunning a policy."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
import sys

import operate_native as operator
from audit_fit import pinned_members
from qualify import fetch


def intervals(steps, inside):
    spans = []
    start = None
    for step, present in zip(steps, inside, strict=True):
        if present and start is None:
            start = step
        elif not present and start is not None:
            spans.append([start, step-1])
            start = None
    if start is not None:
        spans.append([start, steps[-1]])
    return spans


def episode(records, audit):
    states = [row for row in records if row['kind'] in ('reset', 'control')]
    steps = [row['step'] for row in states]
    assert steps == list(range(audit['controls']+1))
    assert states[0]['physical_root_sha256'] == audit['physical_root_sha256']
    dxy = [1000 * row['dxy_m'] for row in states]
    yaw = [abs(row['yaw_deg']) for row in states]
    position = [row['dxy_m'] <= .015 for row in states]
    orientation = [value <= 5. for value in yaw]
    joint = [a and b for a, b in zip(position, orientation, strict=True)]
    pos_spans, yaw_spans, joint_spans = (intervals(steps, mask) for mask in (position, orientation, joint))
    pos_first = pos_spans[0][0] if pos_spans else None
    yaw_first = yaw_spans[0][0] if yaw_spans else None
    assert pos_first == audit['first_position_threshold_step']
    assert yaw_first == audit['first_orientation_threshold_step']
    assert bool(joint_spans) == (audit['status'] == 'SUCCESS')
    assert records[-1]['kind'] == 'terminal' and records[-1]['status'] == audit['status']
    classification = (
        'joint_success' if joint_spans else
        'both_separate' if pos_spans and yaw_spans else
        'position_only' if pos_spans else
        'yaw_only' if yaw_spans else 'neither'
    )
    minimum_step = min(steps, key=dxy.__getitem__)
    yaw_minimum_step = min(steps, key=yaw.__getitem__)
    return dict(endpoint_id=audit['endpoint_id'], root_id=audit['evaluation_root_id'], status=audit['status'],
        phase=classification, position_spans_inclusive=pos_spans, yaw_spans_inclusive=yaw_spans,
        joint_spans_inclusive=joint_spans, first_position_step=pos_first,
        yaw_at_first_position_deg=yaw[pos_first] if pos_first is not None else None,
        first_position_exit_step=pos_spans[0][1]+1 if pos_spans and pos_spans[0][1] < steps[-1] else None,
        first_yaw_step=yaw_first, position_at_first_yaw_mm=dxy[yaw_first] if yaw_first is not None else None,
        minimum_position_step=minimum_step, minimum_position_mm=dxy[minimum_step],
        yaw_at_minimum_position_deg=yaw[minimum_step], minimum_yaw_step=yaw_minimum_step,
        minimum_yaw_deg=yaw[yaw_minimum_step], position_at_minimum_yaw_mm=dxy[yaw_minimum_step],
        first_prolonged_contact_gap=audit['behavior']['first_prolonged_contact_gap'])


def main():
    base = operator.base
    spec = operator.load(operator.FORMAL)
    matrix_path = operator.HERE/'NATIVE_MATRIX_001.json'
    matrix = base.read(matrix_path)
    assert matrix['contract_id'] == spec['contract_id'] and matrix['valid_cells'] == 32
    sys.path.append(str(operator.ROOT/'.runtime/kaggle_adapter_20261024/venv/Lib/site-packages'))
    cases, input_receipts = [], []
    for shard in spec['shards']:
        folder = operator.FORMAL/f"shard_{shard['id']:02d}"
        received = base.read(folder/'ARCHIVE_ACCEPTANCE.json')
        compact_path = folder/'drive_relay/AB_B_B02A_RESULT.json'
        compact = base.read(compact_path)
        audit_path = folder/'NATIVE_AUDIT.json'
        audit = base.read(audit_path)
        assert audit['status'] == 'MATCHED_NATIVE_SHARD_VERIFIED' and audit['contract_id'] == spec['contract_id']
        assert audit['compact'] == received['compact_result'] == base.proof(compact_path)
        assert audit['compute'] == received['compute'] and audit['archive'] == received['uploaded']
        pin = {key: received['uploaded'][key] for key in ('bytes', 'sha256')}
        raw = fetch(dict(compute=received['compute'], archive=pin), shard['archive_cap_bytes'])
        members = pinned_members(raw, compact['archive']['members'])
        detail = json.loads(members['SHARD_RESULT.json'])
        for item, trial in zip(detail['evaluations'], audit['rows'], strict=True):
            assert item['evaluation_root_id'] == trial['evaluation_root_id']
            records = list(map(json.loads, gzip.decompress(members[item['trace_file']]).splitlines()))
            cases.append(episode(records, trial))
        input_receipts.append(dict(shard=shard['id'], compute=received['compute'],
                                   compact=received['compact_result'], audit=base.proof(audit_path), archive=pin))
    assert len(cases) == len({(row['endpoint_id'],row['root_id']) for row in cases}) == 32
    counts = {arm: dict(Counter(row['phase'] for row in cases if row['endpoint_id'].startswith(arm+'_')))
              for arm in ('HISTORICAL','RECOVERY')}
    result = dict(status='POSE_PHASES_RECONCILED_32', observed_utc=datetime.now(timezone.utc).isoformat(),
                 contract_id=spec['contract_id'], input_receipts=input_receipts, matrix=base.proof(matrix_path),
                 cases=cases, phase_counts=counts, new_policy_calls=0, new_native_controls=0,
                 method='Descriptive audit of original control snapshots with frozen position/yaw success thresholds.')
    base.write(operator.HERE/'POSE_PHASE_AUDIT_001.json',result)
    print(json.dumps({'status':result['status'], 'counts':counts}))


if __name__ == '__main__':
    main()
