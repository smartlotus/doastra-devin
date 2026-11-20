"""Use the original reset goal centroid in a post-hoc mechanism comparison."""
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render_pair import ROOT, WORK, proof, read, require, commit


def run():
    started = time.monotonic()
    freeze = read(WORK / 'FREEZE_003.json')
    require(proof(Path(__file__).read_bytes()) == freeze['code'], 'frozen readout changed')
    for relative, expected in freeze['inputs'].items():
        require(proof((ROOT / relative).read_bytes()) == expected, 'frozen source changed')
    code = HERE.parent / 'direct_visual_progress_cpu/analyze.py'
    spec = importlib.util.spec_from_file_location('fixed_visual_metrics', code)
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    images, original = read(WORK / 'RESULT_002.json'), read(WORK / 'ANALYSIS_002.json')
    require(images['status'] == 'COMPLETE' and original['decision'] == 'NO_TRIAGE_ADMISSION',
            'original result or decision differs')
    points, drift = [], []
    for root in images['roots']:
        frames = {row['step']: row for row in root['frames']}
        reset = frames[0]
        goal = reset['yellow']['xy']
        require(reset['yellow']['available'], 'reset goal centroid unavailable')
        drift.append(dict(root_id=root['root_id'], stored_frames=len(frames),
                          physical_goal_max_displacement_m=max(math.dist(reset['goal_anchor_xy_m'], row['goal_anchor_xy_m'])
                                                               for row in frames.values()),
                          visible_goal_max_displacement_pixels=max(math.dist(goal, row['yellow']['xy'])
                                                                   for row in frames.values() if row['yellow']['available']),
                          yellow_count_range=[min(row['yellow']['count'] for row in frames.values()),
                                              max(row['yellow']['count'] for row in frames.values())]))
        for window in root['windows']:
            source = next(row for row in original['rows'] if row['root_id'] == root['root_id']
                          and row['end'] == window['end'])
            point = dict(source)
            for field, start in (('fixed_adjacent', window['end'] - 1), ('fixed_memory', window['start'])):
                mode = 'adjacent' if field.endswith('adjacent') else 'memory'
                point[field] = None if source[mode] is None else (
                    math.dist(frames[start]['green']['xy'], goal) - math.dist(frames[window['end']]['green']['xy'], goal))
            points.append(point)
    common = [row for row in points if row['fixed_adjacent'] is not None and row['fixed_memory'] is not None]
    fields = ('adjacent', 'memory', 'fixed_adjacent', 'fixed_memory')
    metrics = {field: compare.metrics(common, field, 1.) for field in fields}
    roots = {}
    for name in ('ncal-r06', 'ncal-r01'):
        full, paired = ([row for row in group if row['root_id'] == name] for group in (points, common))
        roots[name] = dict(planned=len(full), paired=len(paired), performance={
            field: compare.metrics(paired, field, 1.) for field in fields})
    memory, adjacent = metrics['fixed_memory'], metrics['fixed_adjacent']
    checks = dict(coverage=all(row['paired'] >= .8 * row['planned'] for row in roots.values()),
                  exposure=memory['positive'] >= 3 and memory['true_neutral'] >= 6,
                  rank=memory['auc'] is not None and adjacent['auc'] is not None
                       and memory['auc'] >= .75 and memory['auc'] - adjacent['auc'] >= .10,
                  detects_half=memory['positive'] > 0 and memory['missed_positive'] <= memory['positive'] / 2,
                  neutral_error=memory['true_neutral'] > 0
                                and memory['false_nonneutral'] <= memory['true_neutral'] / 4)
    require(time.monotonic() - started < 60, 'analysis deadline reached')
    result = dict(schema='ab-b-stationary-goal-readout-v1', observed_utc=datetime.now(timezone.utc).isoformat(),
                  freeze=proof((WORK / 'FREEZE_003.json').read_bytes()),
                  original_decision=original['decision'], decision='EXPLORATORY_SIGNAL' if all(checks.values())
                  else 'NO_TRIAGE_ADMISSION', checks=checks, full_windows=len(points), paired_windows=len(common),
                  metrics=metrics, roots=roots, drift=drift, rows=points,
                  elapsed_seconds=time.monotonic() - started,
                  new_work=dict(rendered_observations=0, physics_steps=0, policy_queries=0,
                                teacher_queries=0, optimizer_updates=0, model_fits=0))
    commit(WORK / 'ANALYSIS_003.json', result)
    print(json.dumps({key: value for key, value in result.items() if key not in ('rows', 'roots')}))


if __name__ == '__main__':
    run()
