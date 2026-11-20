"""Extract action-selection evidence from a verified A03 archive in the cloud.

The caller stages the accepted archive in a cloud working directory. This
program emits only compact numeric summaries and never executes a policy.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile


ARMS = ('H6', 'H1', 'TE', 'RDE', 'PACE', 'H6_shadow')
KNOWN = {'SUCCESS', 'VALID_POLICY_FAILURE'}
RESULT_NAME = 'AB_A_MECHANISM_RESULT.json'


def digest(stream):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(1024**2), b''):
        sha.update(block)
    return sha.hexdigest()


def checked_trace(archive, member, episode):
    name = f"TRACE_{episode['unit_id']}.jsonl.gz"
    if (member.name != name or episode['journal'] != name or not member.isfile()
            or member.size != episode['output_bytes']):
        raise ValueError('A03 trace identity differs from the accepted episode')
    with archive.extractfile(member) as raw:
        compressed = raw.read()
    if hashlib.sha256(compressed).hexdigest() != episode['journal_sha256']:
        raise ValueError('A03 trace digest differs')
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as data:
        initial, terminal, controls = None, None, []
        while line := data.readline(128*1024+1):
            if len(line) > 128*1024 or terminal is not None:
                raise ValueError('A03 trace record bound or terminal order differs')
            record = json.loads(line)
            kind = record['kind']
            if kind == 'initial':
                if initial is not None or controls or record['unit']['unit_id'] != episode['unit_id']:
                    raise ValueError('A03 initial trace identity differs')
                initial = record
            if initial is None:
                raise ValueError('A03 trace lacks initial identity')
            if kind == 'control':
                step = record['trace']
                if step['control'] != len(controls) or len(controls) >= 1000:
                    raise ValueError('A03 trace control order differs')
                controls.append(step)
            elif kind == 'terminal':
                terminal = record
    if (initial is None or terminal is None or len(controls) != episode['controls']
            or terminal['status'] != episode['status']
            or terminal['termination_reason'] != episode['termination_reason']):
        raise ValueError('A03 trace terminal outcome or committed control count differs')
    return initial, controls


def behavior(steps, episode):
    path, repeats, longest, run = 0., 0, 0, 0
    previous = None
    for step in steps:
        action = step['action']
        if previous is not None:
            path += math.dist(action, previous)
        if action == previous:
            repeats += 1
            run += 1
        else:
            run = 1
        longest = max(longest, run)
        previous = action
    terminal = steps[-1]['truth'] if steps else {}
    actions = [step['action'] for step in steps]
    distances = [math.dist(a, b) for a, b in zip(actions, actions[1:])]
    tail = actions[-100:]
    return dict(status=episode['status'], termination_reason=episode['termination_reason'],
        controls=len(steps), queries=episode['policy_queries'], xy_action_path_m=path,
        repeated_xy_transitions=repeats, longest_exact_xy_run=longest,
        mean_xy_step_m=sum(distances)/len(distances) if distances else None,
        rms_xy_step_m=math.sqrt(sum(value*value for value in distances)/len(distances)) if distances else None,
        final_window_controls=len(tail),
        final_window_xy_range_m=[max(a[axis] for a in tail)-min(a[axis] for a in tail)
                                 for axis in (0, 1)] if tail else None,
        last_distance=terminal.get('dxy'), last_diagnostic_yaw=terminal.get('dyaw'))


def selection(step):
    return dict(action=step['action'], reason=step['decision']['reason'],
                contributions=step['decision']['contributions'], queries=step['decision']['queries'])


def alignment_step(step):
    return dict(input_sha256=step['input_sha256'], integration_sha256=step['integration_sha256'],
                **selection(step))


def first_divergence(left, right):
    for index, (h6, h1) in enumerate(zip(left, right)):
        prior_equal = (index == 0 or
                       left[index-1]['integration_sha256'] == right[index-1]['integration_sha256'])
        if h6['action'] != h1['action']:
            previous = left[index-1]['action'] if index else None
            return dict(control=index, prior_integration_equal=prior_equal,
                input_sha256_equal=h6['input_sha256'] == h1['input_sha256'],
                h6=h6, h1=h1,
                previous_executed_xy=previous,
                h6_target_delta_from_previous_m=math.dist(h6['action'], previous) if previous is not None else None,
                h1_target_delta_from_previous_m=math.dist(h1['action'], previous) if previous is not None else None,
                xy_action_delta_m=math.dist(h6['action'], h1['action']))
    return None


def audit(path, accepted):
    receipt = accepted['archive']
    if (receipt['provider_readback'] != 'FULL_BYTE_SHA256_PASS' or not receipt['file_id']
            or accepted['automatic_replay'] is not False or path.stat().st_size != receipt['bytes']):
        raise ValueError('A03 archive lacks matching Drive acceptance')
    with path.open('rb') as stream:
        if digest(stream) != receipt['sha256']:
            raise ValueError('A03 archive SHA-256 differs')
    result = accepted['result']
    cells = {(row['root_id'], row['head'], row['arm']): row for row in result['episodes']}
    if len(cells) != len(result['episodes']):
        raise ValueError('Duplicate A03 cells')
    discordant = []
    for root_id, head in sorted({(r, h) for r, h, _ in cells}):
        h6, h1 = (cells[root_id, head, arm] for arm in ('H6', 'H1'))
        if h6['status'] in KNOWN and h1['status'] in KNOWN and h6['status'] != h1['status']:
            discordant.append((root_id, head))
    wanted = {}
    for root_id, head in discordant:
        for arm in ARMS:
            row = cells[root_id, head, arm]
            if row['status'] in KNOWN:
                wanted[f"TRACE_{row['unit_id']}.jsonl.gz"] = row
    summaries, traces, initial, seen = {}, {}, {}, set()
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            if member.name in seen or len(seen) >= 128:
                raise ValueError('A03 archive manifest differs')
            seen.add(member.name)
            if member.name == RESULT_NAME:
                if not member.isfile() or member.size > 256*1024:
                    raise ValueError('A03 archive compact result exceeds its bound')
                with archive.extractfile(member) as stream:
                    if json.load(stream) != result:
                        raise ValueError('Archived result differs from the compact acceptance')
            if member.name in wanted:
                row = wanted[member.name]
                cell = (row['root_id'], row['head'], row['arm'])
                start, steps = checked_trace(archive, member, row)
                summaries[cell] = behavior(steps, row)
                if row['arm'] in ('H6', 'H1'):
                    initial[cell] = start['root']
                    traces[cell] = [alignment_step(step) for step in steps]
    if RESULT_NAME not in seen or not wanted.keys() <= seen:
        raise ValueError('A03 archive lacks bound evidence')
    pairs = []
    for root_id, head in discordant:
        left, right = (root_id, head, 'H6'), (root_id, head, 'H1')
        if initial[left] != initial[right]:
            raise ValueError('A03 paired traces do not start from the same root')
        arms = {arm: summaries.get((root_id, head, arm), {'status': cells[root_id, head, arm]['status']})
                for arm in ARMS}
        pairs.append(dict(root_id=root_id, head=head, arms=arms,
            first_executed_action_divergence=first_divergence(traces[left], traces[right])))
    return dict(run_id=result['run_id'], contract_id=result['contract_id'],
        drive_file_id=receipt['file_id'], archive_sha256=receipt['sha256'], discordant_pairs=pairs,
        scope='All known H6/H1 discordant pairs in the accepted shard, with the other scheduled arms.',
        causal_adoption_test=False, automatic_replay=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('acceptance', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.acceptance.stat().st_size > 768*1024:
        raise ValueError('A03 acceptance exceeds the metadata bound')
    result = audit(args.archive, json.loads(args.acceptance.read_bytes()))
    payload = json.dumps(result, allow_nan=False, separators=(',', ':')).encode()+b'\n'
    if len(payload) > 256*1024:
        raise ValueError('A03 trajectory result exceeds the compact bound')
    with args.output.open('xb') as stream:
        stream.write(payload)


if __name__ == '__main__':
    main()
