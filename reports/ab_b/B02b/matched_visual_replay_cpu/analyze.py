"""Accept the exact replay receipt and apply the already fixed comparison."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import re

from entry import HERE, RUNTIME, RESULT_NAME, load, proof, read, require, write


def read_comparison_module():
    path = HERE.parent / 'direct_visual_progress_cpu/analyze.py'
    spec = importlib.util.spec_from_file_location('direct_visual_progress', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def eligible(pair):
    return all(first[color]['available'] and last[color]['available']
               and .5 <= last[color]['count'] / first[color]['count'] <= 2
               for first, last in (pair,) for color in ('green', 'yellow'))


def features(first, last):
    def subtract(left, right):
        return [a - b for a, b in zip(left, right, strict=True)]
    green_first, green_last = first['green']['xy'], last['green']['xy']
    initial = subtract(first['yellow']['xy'], green_first)
    final = subtract(last['yellow']['xy'], green_last)
    return [value / 224 for value in (
        subtract(green_last, green_first) + initial + subtract(final, initial))]


def analyze():
    spec, _, _ = load()
    collection = read(RUNTIME / 'COLLECTION_001.json')
    saved = read(RUNTIME / 'SAVE_RESPONSE.json')
    require(collection['contract_id'] == spec['contract_id']
            and collection['kernel_id'] == saved['kernelId'] and collection['version'] == saved['versionNumber'] == 1,
            'collection does not identify the exact replay Save')
    if collection['provider_status'] != 'COMPLETE':
        return dict(status='PROVIDER_TERMINAL_WITHOUT_ACCEPTED_REPLAY', collection=collection)
    body = (RUNTIME / RESULT_NAME).read_bytes()
    require(proof(body) == collection['compact_result'], 'compact saved evidence changed')
    result = json.loads(body)
    require(result['contract_id'] == spec['contract_id'] and result['source'] == spec['source']['compute'],
            'compact evidence contract or original Save differs')
    base = dict(result=proof(body), contract_id=spec['contract_id'], kernel_id=saved['kernelId'], version=1)
    worker = result['worker']
    if result['status'] != 'WORKER_RESULT' or not worker or worker['status'] != 'COMPLETE':
        return dict(base, status='REPLAY_NOT_QUALIFIED', provider=result['status'],
                    worker=None if not worker else worker['status'],
                    failure=result['failure'] or (worker or {}).get('failure'), ledger=result['ledger'])
    expected_counts = dict(resets_attempted=2, resets=2, controls_attempted=201, controls=201,
                           physics_steps=10050, physics_steps_reserved=10050, physics_steps_verified=10050,
                           policy_queries=0, teacher_queries=0, fit_calls=0)
    require(worker['counts'] == result['ledger']['counts'] == expected_counts
            and worker['failure'] is None and result['failure'] is None, 'replay work ledger differs')
    checked_source = worker['source']
    require(checked_source == {**spec['source'], 'member_verification': 'FULL_BYTE_SHA256_PASS'},
            'original archive acceptance differs')
    require(result['active_seconds'] <= spec['active_seconds']
            and worker['mujoco_library_sha256'] == spec['environment']['mujoco_library_sha256']
            and spec['environment']['render_vendor'] in worker['renderer']['vendor'],
            'runtime budget or native renderer proof differs')

    compare = read_comparison_module()
    prior_path, prior_hash = compare.INPUTS['historical']
    prior_raw = prior_path.read_bytes()
    require(proof(prior_raw)['sha256'] == prior_hash, 'historical comparison changed')
    frozen = json.loads(prior_raw)['comparisons']
    points = []
    for root, planned, end in zip(worker['roots'], spec['roots'], (81, 120), strict=True):
        require(all(root[key] == value for key, value in planned.items()) and root['status'] == 'MATCHED'
                and root['end_step'] == root['last_matched_step'] == end
                and root['termination'] == ('SOURCE_SUCCESS' if end == 81 else 'PREFIX_CAP'),
                'planned matched root or prefix differs')
        require(re.fullmatch('[0-9a-f]{64}', root['matched_boundary_sha256']) is not None,
                'ordered integration and observation proof missing')
        frames = {frame['step']: frame for frame in root['frames']}
        require(len(frames) == len(root['frames']), 'duplicated stored frame')
        for time, window in zip(range(6, end + 1, 6), root['windows'], strict=True):
            start = time - 6
            require(window['frame_steps'] == [start, time - 1, time] and window['start'] == start
                    and window['end'] == time, 'history times differ')
            first, previous, last = (frames[t] for t in (start, time - 1, time))
            truth = first['dxy_m'] - last['dxy_m']
            require(window['true_progress_m'] == truth and
                    math.isclose(truth, window['body_origin_progress_m'], abs_tol=1e-12),
                    'label anchor and body-origin distance differ')
            row = dict(root_id=root['root_id'], start=start, end=time, truth=truth, neutral=0.)
            for name, pair in (('adjacent', [previous, last]), ('memory', [first, last])):
                row[name] = row['visual_' + name] = None
                if eligible(pair):
                    row[name], _ = compare.direct(pair)
                    visual = features(*pair)
                    row['visual_' + name] = compare.dot(window['action_features'] + visual,
                                                        frozen['own_' + name]['visual_model'])
            row['action'] = compare.dot(window['action_features'], frozen['own_adjacent']['action_model'])
            points.append(row)
    require(len(points) == 33, 'planned 33 complete windows differ')
    common = [point for point in points if point['adjacent'] is not None and point['memory'] is not None]
    metrics = {field: compare.metrics(common, field, cutoff) for field, cutoff in (
        ('adjacent', 1.), ('memory', 1.), ('visual_adjacent', .001), ('visual_memory', .001),
        ('action', .001), ('neutral', .001))}
    by_root = {}
    for root in spec['roots']:
        name = root['root_id']
        full = [row for row in points if row['root_id'] == name]
        paired = [row for row in common if row['root_id'] == name]
        by_root[name] = dict(planned=len(full), paired=len(paired), performance={
            field: compare.metrics(paired, field, 1.) for field in ('adjacent', 'memory')})
    memory, adjacent = metrics['memory'], metrics['adjacent']
    checks = dict(coverage=all(row['paired'] >= .8 * row['planned'] for row in by_root.values()),
                  exposure=memory['positive'] >= 3 and memory['true_neutral'] >= 6,
                  rank=memory['auc'] is not None and adjacent['auc'] is not None
                       and memory['auc'] >= .75 and memory['auc'] - adjacent['auc'] >= .10,
                  detects_half=memory['positive'] > 0 and memory['missed_positive'] <= memory['positive'] / 2,
                  neutral_error=memory['true_neutral'] > 0
                                and memory['false_nonneutral'] <= memory['true_neutral'] / 4)
    decision = 'SUPPORTS_PROSPECTIVE_OBSERVATION_TEST' if all(checks.values()) else 'NO_TRIAGE_ADMISSION'
    return dict(base, status='REPLAY_QUALIFIED', decision=decision, checks=checks, full_windows=33,
                paired_windows=len(common), metrics=metrics, by_root=by_root, rows=points,
                counts=expected_counts, artifact_scope='Two already opened development trajectories.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    answer = analyze()
    write(output, answer)
    print(json.dumps({key: value for key, value in answer.items() if key != 'rows'}, indent=2))
