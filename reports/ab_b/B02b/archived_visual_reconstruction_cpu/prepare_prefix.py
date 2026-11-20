"""Read exact archived prefixes into a bounded rendering packet."""
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'matched_visual_replay_cpu'))
from entry import ROOT, TASK, ORIGINAL, load, proof, read, require, write
sys.path.insert(0, str(TASK))
from replay import _inputs

WORK = ROOT / '.runtime/ab_b_local_20261110/archived_visual_reconstruction_cpu_001'
FIELDS = ('step', 'time', 'qpos', 'qvel', 'body_xpos', 'body_xquat', 'site_xpos')


def prepare():
    require(not (WORK / 'INPUT_002.json').exists(), 'original prefix input already exists')
    qualification = read(WORK / 'RESULT_001.json')
    require(qualification['status'] == 'EXACT_ARCHIVED_PAIR_MATCH'
            and qualification['history_sha256'] == qualification['expected_history_sha256'],
            'first archived pair does not match')
    spec, _, _ = load()
    upload = read(ORIGINAL / 'ARCHIVE_ACCEPTANCE.json')['uploaded']
    env = dict(os.environ, HTTP_PROXY='http://127.0.0.1:1089', HTTPS_PROXY='http://127.0.0.1:1089')
    child = subprocess.run(['rclone', 'cat', '--count', str(upload['bytes'] + 1),
                            '--contimeout', '10s', '--timeout', '30s', '--retries', '1',
                            '--low-level-retries', '1', 'gdrive:doastra-ab-b-20261110/' + upload['name']],
                           env=env, capture_output=True, timeout=65)
    require(child.returncode == 0, 'original source retrieval failed')
    mapping, sequences = _inputs(spec, child.stdout)
    packet = dict(schema='ab-b-archived-render-prefix-v1', original_archive=proof(child.stdout),
                  source=spec['source']['compute'], native_mapping=mapping,
                  pair_qualification=proof((WORK / 'RESULT_001.json').read_bytes()),
                  scene=spec['environment']['so100_files'], roots=[])
    for planned, (trace, physics, actions) in zip(spec['roots'], sequences, strict=True):
        packet['roots'].append(dict(planned=planned, trace=trace,
                                    physics=[{field: row[field] for field in FIELDS} for row in physics],
                                    actions=[action.tolist() for action in actions]))
    write(WORK / 'INPUT_002.json', packet)
    require((WORK / 'INPUT_002.json').stat().st_size <= 2 * 1024**2, 'input exceeds frozen limit')
    return dict(input=proof((WORK / 'INPUT_002.json').read_bytes()),
                prepared_utc=datetime.now(timezone.utc).isoformat(), source=packet['source'],
                archived_observations=sum(len(row['physics']) for row in packet['roots']))


if __name__ == '__main__':
    import json
    print(json.dumps(prepare()))
