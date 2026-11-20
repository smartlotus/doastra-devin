"""Measure ideal camera projection with archived geometry and no simulator."""
import argparse
from collections import Counter
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent / 'matched_visual_replay_cpu'
sys.path.insert(0, str(REPLAY))
from entry import ORIGINAL, ROOT, TASK, load, proof, read, require, write

sys.path.insert(0, str(TASK))
from replay import _inputs


def pairwise_auc(scores, labels):
    positives = [score for score, label in zip(scores, labels, strict=True) if label >= .001]
    negatives = [score for score, label in zip(scores, labels, strict=True) if label < .001]
    if not positives or not negatives:
        return None
    wins = sum(1 if a > b else .5 if a == b else 0 for a in positives for b in negatives)
    return wins / (len(positives) * len(negatives))


def measure(rows):
    labels = [row['physical_progress_m'] for row in rows]
    scores = {}
    for mode in ('adjacent', 'memory'):
        values = [row[mode + '_normalized_progress'] for row in rows]
        scores[mode] = dict(auc=pairwise_auc(values, labels),
                            opposite_on_nonneutral=sum(label * value < 0 for label, value in
                                                       zip(labels, values) if abs(label) >= .001),
                            nonneutral_exposure=sum(abs(label) >= .001 for label in labels))
    signs = Counter('positive' if value >= .001 else 'negative' if value <= -.001 else 'neutral'
                    for value in labels)
    return dict(windows=len(rows), physical_signs=dict(signs), measurements=scores,
                constant_neutral_auc=pairwise_auc([0] * len(labels), labels))


def camera(scene, spec):
    raw = scene.read_bytes()
    require(proof(raw) == spec['environment']['so100_files']['environment/model/human_env.xml'],
            'authored camera scene differs')
    world = ET.fromstring(raw).find('worldbody')
    camera = world.findall("./camera[@name='top_view']")
    require(len(camera) == 1, 'ambiguous or moving authored camera')
    attributes = camera[0].attrib
    require(set(attributes) == {'name', 'pos', 'euler'} and attributes['euler'].split() == ['0', '0', '0'],
            'authored top camera is not the expected fixed downward camera')
    position = tuple(map(float, attributes['pos'].split()))
    require(len(position) == 3 and all(math.isfinite(value) for value in position), 'invalid camera position')
    return position, proof(raw)


def position_on_plane(point, camera_position):
    cx, cy, cz = camera_position
    x, y, z = point
    depth = cz - z
    require(math.isfinite(depth) and depth > 0, 'point at or behind camera')
    return (x - cx) / depth, (y - cy) / depth


def run(output, proxy):
    spec, _, _ = load()
    exposure_path = REPLAY / 'SOURCE_EXPOSURE_001.json'
    exposure = read(exposure_path)
    require(exposure['contract_id'] == spec['contract_id'], 'original label contract differs')
    scene = (ROOT / '.runtime/ab_a_next_20261112/reports/ab_a_next/reset_sources_cloud_001'
             / 'sources/environment/model/human_env.xml')
    position, scene_proof = camera(scene, spec)
    receipt = read(ORIGINAL / 'ARCHIVE_ACCEPTANCE.json')
    env = dict(os.environ, HTTP_PROXY=proxy, HTTPS_PROXY=proxy)
    remote = 'gdrive:doastra-ab-b-20261110/' + receipt['uploaded']['name']
    process = subprocess.run(['rclone', 'cat', '--count', str(spec['source']['archive']['bytes'] + 1),
                              '--contimeout', '10s', '--timeout', '30s', '--retries', '1',
                              '--low-level-retries', '1', remote], env=env, timeout=65, capture_output=True)
    require(process.returncode == 0, 'bounded original-archive read failed')
    started = time.monotonic()
    mapping, trajectories = _inputs(spec, process.stdout)
    require(proof(process.stdout) == exposure['archive'], 'original archive proof differs')
    block = mapping['site_names'].index('T_block_anchor')
    goal = mapping['site_names'].index('T_sign_anchor')
    body_block = mapping['body_names'].index('T_block')
    body_goal = mapping['body_names'].index('T_sign')
    require([mapping['site_bodyid'][index] for index in (block, goal)] == [body_block, body_goal],
            'anchor ownership differs')
    output_roots = []
    for pin, (states, physics, actions) in zip(exposure['roots'], trajectories, strict=True):
        require(len(states) == len(physics) == len(actions) + 1 == pin['states'], 'prefix length differs')
        distances, heights = [], []
        max_geometry_difference = 0.
        for state, observed in zip(states, physics, strict=True):
            anchors = [observed['site_xpos'][index] for index in (block, goal)]
            bodies = [observed['body_xpos'][index] for index in (body_block, body_goal)]
            max_geometry_difference = max(max_geometry_difference,
                                          *(math.dist(a, b) for a, b in zip(anchors, bodies, strict=True)),
                                          abs(math.dist(anchors[0][:2], anchors[1][:2]) - state['dxy_m']))
            distances.append(math.dist(*(position_on_plane(point, position) for point in anchors)))
            heights.append(anchors[0][2])
        require(max_geometry_difference < 1e-12, 'archived anchors and task distances disagree')
        rows = []
        for end, expected in zip(range(6, len(states), 6), pin['windows'], strict=True):
            start = end - 6
            progress = states[start]['dxy_m'] - states[end]['dxy_m']
            require((start, end, progress) == (expected['start'], expected['end'], expected['progress_m']),
                    'physical label differs from original exposure')
            rows.append(dict(start=start, end=end, physical_progress_m=progress,
                             adjacent_normalized_progress=distances[end - 1] - distances[end],
                             memory_normalized_progress=distances[start] - distances[end]))
        output_roots.append(dict(root_id=pin['root_id'], rows=rows, metrics=measure(rows),
                                 block_height_range_m=[min(heights), max(heights)],
                                 max_anchor_world_distance_error_m=max_geometry_difference))
    pooled = measure([row for root in output_roots for row in root['rows']])
    elapsed = time.monotonic() - started
    require(pooled['windows'] == 33 and elapsed < 60, 'window roster or analysis budget differs')
    result = dict(schema='ab-b-ideal-top-camera-projection-v1', source=spec['source']['compute'],
                  original_archive=exposure['archive'], exposure=proof(exposure_path.read_bytes()),
                  camera_scene=scene_proof, camera_position_m=position,
                  rules=proof((HERE / 'RULES_001.md').read_bytes()), code=proof(Path(__file__).read_bytes()),
                  pooled=pooled, roots=output_roots, analysis_seconds=elapsed,
                  new_physics_steps=0, new_policy_calls=0, input_history_parity_measured=False)
    write(output, result)
    print(pooled)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--proxy', default='http://127.0.0.1:1089')
    args = parser.parse_args()
    run(args.output, args.proxy)
