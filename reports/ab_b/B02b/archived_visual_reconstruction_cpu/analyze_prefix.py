"""Apply the pre-existing observation predicate to exact recovered RGB."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render_pair import ROOT, WORK, proof, read, require, commit
sys.path.insert(0, str(HERE.parent / 'matched_visual_replay_cpu'))
from analyze import eligible, features, read_comparison_module


def analyze():
    freeze = read(WORK / 'FREEZE_002.json')
    require(freeze['analysis'] == proof(Path(__file__).read_bytes()), 'frozen analysis changed')
    for relative, pin in freeze['supporting_files'].items():
        require(proof((ROOT / relative).read_bytes()) == pin, 'frozen comparison changed')
    packet_raw = (WORK / 'INPUT_002.json').read_bytes()
    require(proof(packet_raw) == freeze['input'], 'original prefix input changed')
    packet = json.loads(packet_raw)
    raw = (WORK / 'RESULT_002.json').read_bytes()
    result = json.loads(raw)
    counts = dict(resets=0, executed_actions=0, physics_steps=0, policy_queries=0,
                  teacher_queries=0, optimizer_updates=0, derived_initializations=2,
                  rendered_observations=203, exact_histories=203)
    require(result['status'] == 'COMPLETE' and result['failure'] is None
            and result['counts'] == counts and result['input'] == freeze['input']
            and result['code'] == freeze['code'] and result['source'] == packet['source']
            and result['source_archive'] == packet['original_archive']
            and result['elapsed_seconds'] <= freeze['limits']['active_seconds'], 'reconstruction is not qualified')
    exposure = read(HERE.parent / 'matched_visual_replay_cpu/SOURCE_EXPOSURE_001.json')
    require(exposure['source'] == result['source'] and exposure['archive'] == result['source_archive'],
            'original source exposure differs')
    compare = read_comparison_module()
    prior_path, prior_sha = compare.INPUTS['historical']
    require(proof(prior_path.read_bytes())['sha256'] == prior_sha, 'original fitted comparison changed')
    frozen = read(prior_path)['comparisons']
    points = []
    proofs = []
    for root, original, expected, end in zip(result['roots'], packet['roots'], exposure['roots'], (81, 120), strict=True):
        require(all(root[key] == value for key, value in original['planned'].items())
                and root['status'] == 'EXACT_OBSERVATIONS' and root['root_id'] == expected['root_id']
                and root['end_step'] == root['last_matched_step'] == expected['controls'] == end
                and root['original_boundary_sha256'] == expected['boundary_sha256'],
                'ordered original prefix proof differs')
        ordered = sha256(b''.join(bytes.fromhex(row['observation_sha256']) for row in original['trace'])).hexdigest()
        require(root['ordered_observation_sha256'] == ordered, 'ordered observation digest differs')
        proofs.append(dict(root_id=root['root_id'], exact_histories=end + 1,
                           ordered_observation_sha256=ordered,
                           original_boundary_sha256=root['original_boundary_sha256']))
        frames = {row['step']: row for row in root['frames']}
        require(len(frames) == len(root['frames']), 'duplicate recovered frame')
        for time, window, label in zip(range(6, end + 1, 6), root['windows'], expected['windows'], strict=True):
            start = time - 6
            require(window['start'] == label['start'] == start and window['end'] == label['end'] == time
                    and window['frame_steps'] == [start, time - 1, time], 'original window index differs')
            first, previous, last = (frames[t] for t in (start, time - 1, time))
            truth = first['dxy_m'] - last['dxy_m']
            require(truth == window['true_progress_m'] == label['progress_m']
                    and math.isclose(truth, window['body_origin_progress_m'], abs_tol=1e-12),
                    'original physical progress differs')
            point = dict(root_id=root['root_id'], start=start, end=time, truth=truth, neutral=0.)
            for name, pair in (('adjacent', [previous, last]), ('memory', [first, last])):
                point[name] = point['visual_' + name] = None
                if eligible(pair):
                    point[name], _ = compare.direct(pair)
                    point['visual_' + name] = compare.dot(window['action_features'] + features(*pair),
                                                          frozen['own_' + name]['visual_model'])
            point['action'] = compare.dot(window['action_features'], frozen['own_adjacent']['action_model'])
            points.append(point)
    require(len(points) == 33 and sum(p['truth'] >= .001 for p in points) == 9
            and sum(abs(p['truth']) < .001 for p in points) == 12, 'original label inventory differs')
    common = [point for point in points if point['adjacent'] is not None and point['memory'] is not None]
    fields = (('adjacent', 1.), ('memory', 1.), ('visual_adjacent', .001),
              ('visual_memory', .001), ('action', .001), ('neutral', .001))
    metrics = {field: compare.metrics(common, field, threshold) for field, threshold in fields}
    for field in ('action', 'visual_adjacent', 'visual_memory', 'neutral'):
        metrics[field]['mae_mm'] = (1000 * math.fsum(abs(row[field] - row['truth']) for row in common) / len(common)
                                    if common else None)
    by_root = {}
    for root in exposure['roots']:
        name = root['root_id']
        full = [point for point in points if point['root_id'] == name]
        paired = [point for point in common if point['root_id'] == name]
        by_root[name] = dict(planned=len(full), paired=len(paired), performance={
            field: compare.metrics(paired, field, cutoff) for field, cutoff in fields})
    memory, adjacent = metrics['memory'], metrics['adjacent']
    checks = dict(coverage=all(row['paired'] >= .8 * row['planned'] for row in by_root.values()),
                  exposure=memory['positive'] >= 3 and memory['true_neutral'] >= 6,
                  rank=memory['auc'] is not None and adjacent['auc'] is not None
                       and memory['auc'] >= .75 and memory['auc'] - adjacent['auc'] >= .10,
                  detects_half=memory['positive'] > 0 and memory['missed_positive'] <= memory['positive'] / 2,
                  neutral_error=memory['true_neutral'] > 0
                                and memory['false_nonneutral'] <= memory['true_neutral'] / 4)
    return dict(schema='ab-b-archived-render-analysis-v1', status='EXACT_OBSERVATIONS_QUALIFIED',
                decision='SUPPORTS_PROSPECTIVE_OBSERVATION_TEST' if all(checks.values()) else 'NO_TRIAGE_ADMISSION',
                freeze=proof((WORK / 'FREEZE_002.json').read_bytes()), result=proof(raw),
                checks=checks, full_windows=33, paired_windows=len(common), metrics=metrics, by_root=by_root,
                roots=proofs, rows=points, counts=counts,
                scope='Two previously opened development prefixes; archived physics labels; no new physical replay.')


if __name__ == '__main__':
    result = analyze()
    commit(WORK / 'ANALYSIS_002.json', result)
    print(json.dumps({key: value for key, value in result.items() if key not in ('rows', 'roots', 'by_root')}))
