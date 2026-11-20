"""Pin two original observer records and their adjacent history identity."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent / 'matched_visual_replay_cpu'
sys.path.insert(0, str(REPLAY))
from entry import ROOT, TASK, ORIGINAL, load, proof, read, require, write
sys.path.insert(0, str(TASK))
from replay import _inputs

WORK = ROOT / '.runtime/ab_b_local_20261110/archived_visual_reconstruction_cpu_001'


def prepare():
    require(not WORK.exists(), 'existing reconstruction input must be retained')
    spec, _, _ = load()
    reset_dir = ROOT / '.runtime/ab_b_local_20261110/local_visual_reset_qualification_001'
    reset = read(reset_dir / 'RESET_RESULT_001.json')
    require(reset['status'] == 'EXACT_RESET_MATCH' and all(reset['match'].values()),
            'local renderer lacks reset parity')
    upload = read(ORIGINAL / 'ARCHIVE_ACCEPTANCE.json')['uploaded']
    env = dict(os.environ, HTTP_PROXY='http://127.0.0.1:1089', HTTPS_PROXY='http://127.0.0.1:1089')
    child = subprocess.run(['rclone', 'cat', '--count', str(upload['bytes'] + 1),
                            '--contimeout', '10s', '--timeout', '30s', '--retries', '1',
                            '--low-level-retries', '1', 'gdrive:doastra-ab-b-20261110/' + upload['name']],
                           env=env, capture_output=True, timeout=65)
    require(child.returncode == 0, 'original source retrieval failed')
    mapping, sequences = _inputs(spec, child.stdout)
    states, physical, _ = sequences[0]
    require(spec['roots'][0]['root_id'] == 'ncal-r06' and physical[5]['step'] == 5
            and physical[6]['step'] == 6, 'unexpected original frame pair')
    packet = dict(schema='ab-b-archived-render-pair-v1', root_id='ncal-r06', frame_steps=[5, 6],
                  original_archive=proof(child.stdout), source=spec['source']['compute'],
                  reset_proof=proof((reset_dir / 'RESET_RESULT_001.json').read_bytes()),
                  native_mapping=mapping, physics=[physical[5], physical[6]],
                  expected_history_sha256=states[6]['observation_sha256'],
                  expected_integration_sha256=[states[i]['integration_sha256'] for i in (5, 6)],
                  scene=spec['environment']['so100_files'])
    WORK.mkdir()
    write(WORK / 'INPUT_001.json', packet)
    return dict(input=proof((WORK / 'INPUT_001.json').read_bytes()), observed_utc=datetime.now(timezone.utc).isoformat(),
                original_source=packet['source'])


if __name__ == '__main__':
    print(json.dumps(prepare()))
