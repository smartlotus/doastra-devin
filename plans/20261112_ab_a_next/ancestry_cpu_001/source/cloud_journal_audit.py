"""Historical-journal parser. Call only inside an explicitly authorized cloud job.

No model, optimizer, simulator, renderer, subprocess or network client is imported.
Archive bytes and every member must match the already accepted A0 inventory.
"""
from collections import Counter
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tarfile
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def read_archive(path, entry, deadline):
    """Verify complete compressed bytes and all members; retain only JSON journals."""
    expected = entry['uploaded']
    require(path.stat().st_size == expected['bytes'], 'Archive byte count differs')
    with path.open('rb') as source:
        digest = hashlib.sha256()
        while block := source.read(1024**2):
            require(time.monotonic() < deadline, 'CPU audit deadline reached')
            digest.update(block)
    require(digest.hexdigest() == expected['sha256'], 'Archive SHA-256 differs')
    indexed = {item['name']: item for item in entry['files']}
    require(len(indexed) == len(entry['files']) <= 192, 'Archive inventory differs')
    kept, seen, total = {}, set(), 0
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            require(time.monotonic() < deadline, 'CPU audit deadline reached')
            expected_member = indexed.get(member.name)
            require(member.name not in seen and expected_member is not None and member.isfile(), 'Unexpected archive member')
            require(member.size == expected_member['bytes'] and member.size <= 128*1024**2, 'Member size differs or exceeds bound')
            seen.add(member.name)
            total += member.size
            require(total <= 4*1024**3, 'Expanded archive exceeds bound')
            wanted = member.name.endswith(('.json', '.jsonl.gz'))
            digest, parts = hashlib.sha256(), []
            with archive.extractfile(member) as source:
                while block := source.read(1024**2):
                    require(time.monotonic() < deadline, 'CPU audit deadline reached')
                    digest.update(block)
                    if wanted:
                        parts.append(block)
            require(digest.hexdigest() == expected_member['sha256'], 'Member SHA-256 differs')
            if wanted:
                kept[member.name] = b''.join(parts)
    require(seen == set(indexed), 'Archive member missing')
    return kept


def records(body, deadline=math.inf):
    """Bounded per-record gzip decoding without extraction or deserialization hooks."""
    result, total = [], 0
    with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
        while line := stream.readline(128*1024+1):
            require(time.monotonic() < deadline, 'CPU audit deadline reached')
            total += len(line)
            require(len(line) <= 128*1024 and total <= 128*1024**2 and len(result) < 5000,
                    'Journal record/expanded size bound exceeded')
            result.append(json.loads(line))
    require(bool(result), 'Empty journal')
    return result


def distribution(values):
    return dict(n=len(values), minimum=min(values), median=statistics.median(values), maximum=max(values)) if values else None


def motion(actions):
    require(all(len(action) == 2 and all(math.isfinite(value) for value in action) for action in actions),
            'Action is not finite physical XY')
    increments = [[b[axis]-a[axis] for axis in (0, 1)] for a, b in zip(actions, actions[1:])]
    lengths = [math.hypot(*delta) for delta in increments]
    nonzero = [delta for delta, length in zip(increments, lengths) if length > 0]
    angles = []
    for left, right in zip(increments, increments[1:]):
        denominator = math.hypot(*left)*math.hypot(*right)
        if denominator:
            cosine = sum(a*b for a, b in zip(left, right))/denominator
            angles.append(math.degrees(math.acos(max(-1., min(1., cosine)))))
    sine = sum(delta[1]/math.hypot(*delta) for delta in nonzero)
    cosine = sum(delta[0]/math.hypot(*delta) for delta in nonzero)
    resultant = math.hypot(sine, cosine)/len(nonzero) if nonzero else None
    tail = actions[-100:]
    return dict(target_norm_m=distribution([math.hypot(*action) for action in actions]),
        target_increment_norm_m=distribution(lengths),
        target_increment_rms_m=math.sqrt(sum(value*value for value in lengths)/len(lengths)) if lengths else None,
        direction_circular_mean_deg=math.degrees(math.atan2(sine, cosine)) if resultant and resultant > 1e-12 else None,
        direction_resultant=resultant, zero_increments=sum(value == 0 for value in lengths),
        consecutive_target_increment_angle_deg=distribution(angles),
        late_window_controls=len(tail), late_target_range_m=[max(row[axis] for row in tail)-min(row[axis] for row in tail)
            for axis in (0, 1)] if tail else None)


def divergence(left, right, start=0):
    for index, (a, b) in enumerate(zip(left, right)):
        if a['action'] != b['action']:
            previous_equal = left[index-1]['integration_sha256'] == right[index-1]['integration_sha256'] if index else None
            return dict(control=start+index, previous_integration_equal=previous_equal,
                        target_difference_m=math.dist(a['action'], b['action']))
    return dict(control=None, reason='NO_ACTION_DIFFERENCE_IN_SHARED_EXECUTED_PREFIX', shared_controls=min(len(left), len(right)))


def audit_a03(bodies, entry, deadline=math.inf):
    result = json.loads(bodies['AB_A_MECHANISM_RESULT.json'])
    require(result['run_id'] == entry['run_id'] and result['contract_id'] == entry['contract'], 'A03 run/contract differs')
    episodes = result['episodes']
    require(len(episodes) == 72 and len({row['unit_id'] for row in episodes}) == 72, 'A03 denominator differs')
    require([row['unit_id'] for row in episodes] == entry['expected_unit_ids'], 'A03 frozen unit order differs')
    rows, by_cell, initials = [], {}, {}
    for episode in episodes:
        require(time.monotonic() < deadline, 'CPU audit deadline reached')
        body = bodies[episode['journal']]
        require(len(body) == episode['output_bytes'] and sha(body) == episode['journal_sha256'], 'A03 trace binding differs')
        journal = records(body, deadline)
        require(journal[0]['kind'] == 'initial' and journal[0]['unit']['unit_id'] == episode['unit_id'], 'A03 initial differs')
        require(journal[-1]['kind'] == 'terminal' and journal[-1]['status'] == episode['status']
                and journal[-1]['termination_reason'] == episode['termination_reason'], 'A03 terminal differs')
        steps = [row['trace'] for row in journal if row['kind'] == 'control']
        require([row['control'] for row in steps] == list(range(episode['controls'])), 'A03 control order differs')
        require(sum(row['kind'] == 'terminal' for row in journal) == 1, 'A03 repeated terminal')
        successes = [step['control']+1 for step in steps if step['terminated']]
        full_success = episode['status'] == 'SUCCESS'
        require(full_success == bool(successes) == episode['full_success'] == journal[-1]['full_success'], 'A03 success flag differs')
        require(not successes or successes == [len(steps)], 'A03 controls after first success')
        require(episode['first_success_control'] == (successes[0] if successes else None)
                == journal[-1]['first_success_control'], 'A03 first success differs')
        reason = episode['termination_reason']
        require(all(not step['truncated'] or step['control'] == 999 for step in steps), 'A03 premature truncation')
        if reason == 'ORIGINAL_NATIVE_INITIAL_SUCCESS':
            require(journal[0]['root']['initial_success'] and not steps and episode['status'] == 'INVALID_INITIAL', 'A03 initial-success exclusion differs')
        if reason == 'NATIVE_HORIZON':
            require(len(steps) == 1000 and not full_success, 'A03 native horizon differs')
        invalids = [row for row in journal if row['kind'] == 'invalid']
        require(bool(invalids) == (reason == 'SELECTED_ACTION_OUTSIDE_ENVELOPE'), 'A03 refusal disposition differs')
        if invalids:
            require(len(invalids) == 1 and invalids[0]['control'] == len(steps), 'A03 refusal control differs')
            xy = invalids[0]['decision']['action']
            require(not (.075 <= xy[0] <= .39 and -.17 <= xy[1] <= .17), 'A03 refused action is legal')
        queries = [row for row in journal if row['kind'] == 'query' and row['query']['kind'] == 'active']
        query_controls = [row['control'] for row in queries]
        require(len(queries) == episode['policy_queries'], 'A03 query count differs')
        require(sum(row['kind'] == 'query' and row['query']['kind'] == 'shadow' for row in journal) == episode['shadow_queries'], 'A03 shadow count differs')
        ages = [step['control']-term['input_control'] for step in steps for term in step['decision']['contributions']]
        # Distinguish observed contribution ages from a causal plan-age manipulation.
        usage, arrivals = {}, {}
        for step in steps:
            for term in step['decision']['contributions']:
                usage.setdefault(term['plan_id'], set()).add(term['lane'])
                arrivals[term['plan_id']] = term['input_control']
        truncated = None
        if episode['arm'] in ('H6', 'H1', 'PACE', 'H6_shadow'):
            starts = sorted(arrivals, key=arrivals.get)
            truncated = sum(max(0, 6-max(usage[plan])-1) for plan in starts[:-1])
        row = dict(root_id=episode['root_id'], head_id=episode['head'], unit_id=episode['unit_id'], arm=episode['arm'],
            outcome=episode['status'], termination_reason=episode['termination_reason'], controls=len(steps),
            policy_queries=len(queries), shadow_queries=episode['shadow_queries'],
            query_intervals=distribution([b-a for a, b in zip(query_controls, query_controls[1:])]),
            contributing_plan_ages=distribution(ages), abandoned_tail_lanes_at_replacement=truncated,
            forced_choices=sum(bool(step['decision']['forced']) for step in steps),
            initial_success_exclusion=episode['termination_reason'] == 'ORIGINAL_NATIVE_INITIAL_SUCCESS',
            envelope_refusal=episode['termination_reason'] == 'SELECTED_ACTION_OUTSIDE_ENVELOPE',
            member=episode['journal'], member_sha256=episode['journal_sha256'],
            motion=motion([step['action'] for step in steps]))
        cell = episode['root_id'], episode['head'], episode['arm']
        require(cell not in by_cell, 'A03 duplicate root/head/arm')
        by_cell[cell], initials[cell] = steps, journal[0]['root']
        rows.append(row)
    pairs = []
    for root, head in sorted({(row['root_id'], row['head_id']) for row in rows}):
        left = by_cell[root, head, 'H6']
        for arm in ('H1', 'TE', 'RDE', 'PACE', 'H6_shadow'):
            cell = root, head, arm
            require(initials[root, head, 'H6'] == initials[cell], 'A03 physical root differs across arms')
            comparison = divergence(left, by_cell[cell])
            index = comparison['control']
            if index is not None:
                comparison['input_equal_at_divergence'] = left[index]['input_sha256'] == by_cell[cell][index]['input_sha256']
            differences = {key: next((index for index, (a, b) in enumerate(zip(left, by_cell[cell])) if a[key] != b[key]), None)
                           for key in ('observation_sha256', 'integration_sha256')}
            pairs.append(dict(root_id=root, head_id=head, reference='H6', comparison=arm,
                initial_identity_equal=True, first_action_divergence=comparison,
                first_post_control_observation_difference=differences['observation_sha256'],
                first_integration_difference=differences['integration_sha256']))
    return dict(rows=rows, comparisons=pairs, statuses=dict(Counter(row['outcome'] for row in rows)))


def check_a04_branch(journal, row, action, meta, deadline=math.inf):
    cut, branch = row['slot']['control'], row['branches'][action]
    require(journal[0] == dict(kind='restore', cut_identity=row['cut_identity'], intervention=action), 'A04 restore identity differs')
    plan = meta['queue']['old' if action == 'continue' else 'new']
    steps, query_controls, invalid = [], [], None
    terminal = None
    for record in journal[1:]:
        require(time.monotonic() < deadline, 'CPU audit deadline reached')
        require(terminal is None, 'A04 records after terminal')
        expected, kind = cut+len(steps), record['kind']
        if kind == 'query':
            require(expected > cut and (expected-cut-1) % 6 == 0 and expected not in query_controls, 'A04 query clock differs')
            plan = record['plan']
            require(plan['queried_at'] == expected and plan['available_at'] == expected
                    and plan['source_id'] == row['slot']['source_id'], 'A04 query binding differs')
            query_controls.append(expected)
        elif kind in ('control', 'invalid_action'):
            require(invalid is None and record['control'] == expected, 'A04 control/invalid order differs')
            lane = expected-plan['queried_at']
            require(0 <= lane < 6 and record['lane'] == lane and record['plan_id'] == plan['plan_id']
                    and record['action'] == plan['actions'][lane], 'A04 action/lane alignment differs')
            require(expected == cut or (expected-cut-1) % 6 != 0 or expected in query_controls, 'A04 expected query missing')
            legal = .075 <= record['action'][0] <= .39 and -.17 <= record['action'][1] <= .17
            require(legal == (kind == 'control'), 'A04 envelope classification differs')
            if kind == 'invalid_action':
                invalid = record
            else:
                require(not steps or not steps[-1]['terminated'], 'A04 continued after success')
                require(not record['truncated'] or expected == 999, 'A04 premature truncation')
                require(record['truth_before']['control'] == expected and record['truth_after']['control'] == expected+1
                        and math.isclose(record['truth_after']['time']-record['truth_before']['time'], .1, abs_tol=1e-10, rel_tol=0),
                        'A04 native clock differs')
                steps.append(record)
        elif kind == 'terminal':
            terminal = record
        else:
            raise ValueError('Unexpected A04 record')
    require(terminal is not None and terminal['status'] == branch['status'] and terminal['reason'] == branch['reason']
            and terminal['completed_controls'] == len(steps) == branch['completed_controls'], 'A04 terminal differs')
    require(any(step['terminated'] for step in steps) == branch['full_success'], 'A04 native success differs')
    require(branch['full_success'] == (branch['status'] == 'SUCCESS'), 'A04 success status differs')
    if branch['full_success']:
        require(steps[-1]['terminated'] and branch['reason'] == 'ORIGINAL_NATIVE_FULL_SUCCESS', 'A04 success terminal differs')
    if branch['reason'] == 'NATIVE_HORIZON':
        require(cut+len(steps) == 1000 and not branch['full_success'], 'A04 native horizon differs')
    require((invalid is not None) == (branch['reason'] == 'SELECTED_ACTION_OUTSIDE_ENVELOPE'), 'A04 refusal record differs')
    return steps, dict(action=action, controls=len(steps), outcome=branch['status'], termination_reason=branch['reason'],
        query_count=len(query_controls), query_clock='cut+1+6k', invalid_action_control=invalid['control'] if invalid else None,
        first_action=steps[0]['action'] if steps else None, first_truth_before=steps[0]['truth_before'] if steps else None,
        member=branch['evidence'], member_sha256=branch['evidence_sha256'], motion=motion([step['action'] for step in steps]))


def audit_a04(bodies, entry, deadline=math.inf):
    result = json.loads(bodies['AB_A_PAIR_RESULT.json'])
    require(result['run_id'] == entry['run_id'] and result['binding'] == entry['contract'], 'A04 run/binding differs')
    labels = result['pair_labels']
    require(len(labels['rows']) == 32, 'A04 planned denominator differs')
    require([row['slot'] for row in labels['rows']] == entry['expected_slots'], 'A04 frozen slot identity/order differs')
    output = []
    for row in labels['rows']:
        require(time.monotonic() < deadline, 'CPU audit deadline reached')
        require(set(row['branches']) == {'continue', 'replace'}, 'A04 branch set differs')
        slot = row['slot']
        item = dict(root_id=slot['root_id'], head_id=slot['head'], cut_id=slot['cut_id'], cut_phase=slot['control'],
                    label=row['label'], missing_reasons=row['missing_reasons'], branches=[])
        if row['cut_identity'] is None:
            journal = records(bodies[f"capture_{slot['root_id']}.jsonl.gz"], deadline)
            successes = [record['control']+1 for record in journal if record['kind'] == 'control' and record['terminated']]
            require(len(successes) == 1 and successes[0] <= slot['control']
                    and 'CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS' in row['missing_reasons'], 'A04 missing-cut parent differs')
            item['parent_first_success_control'] = successes[0]
        else:
            meta = json.loads(bodies[f"CUT_{slot['cut_id']}.json"])
            require(meta['cut_identity'] == row['cut_identity'] and meta['features'] == row['features'], 'A04 cut metadata differs')
            branch_steps = {}
            for action in ('continue', 'replace'):
                branch = row['branches'][action]
                require(sha(bodies[branch['evidence']]) == branch['evidence_sha256'], 'A04 branch binding differs')
                branch_steps[action], summary = check_a04_branch(records(bodies[branch['evidence']], deadline), row, action, meta, deadline)
                item['branches'].append(summary)
            if all(item['branches'][index]['first_truth_before'] is not None for index in (0, 1)):
                require(item['branches'][0]['first_truth_before'] == item['branches'][1]['first_truth_before'], 'A04 paired restored truth differs')
            require(row['label'] == int(row['branches']['replace']['full_success'])-int(row['branches']['continue']['full_success']),
                    'A04 label sign differs')
            item['first_action_divergence'] = divergence(branch_steps['continue'], branch_steps['replace'], slot['control'])
            item['cut_identity'] = row['cut_identity']
            item['features'] = row['features']
        output.append(item)
    return dict(rows=output, feature_fields=labels['feature_fields'], label_definition='success(replace)-success(continue)',
                labels=dict(Counter(str(row['label']) for row in output)))


def audit_one(path, entry, deadline):
    bodies = read_archive(Path(path), entry, deadline)
    result = audit_a03(bodies, entry, deadline) if 'a03_mechanism' in entry['run_id'] else audit_a04(bodies, entry, deadline)
    return dict(schema='ab-a-next-cloud-population-audit-v1', source_run_id=entry['run_id'],
        source_contract=entry['contract'], source_archive=entry['uploaded'], verified_member_count=len(entry['files']),
        row_selection='ALL_PLANNED_IN_ORIGINAL_ORDER', zero_model_loads=True, native_calls=0, policy_queries=0,
        optimizer_updates=0, automatic_replay=False, result=result)
