"""Count actual comparison labels and pin boundary proofs before visual replay."""
import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

from entry import ORIGINAL, TASK, load, proof, read, require, write

sys.path.insert(0, str(TASK))
from replay import _inputs


def summarize(spec, raw):
    _, trajectories = _inputs(spec, raw)
    roots = []
    for planned, (states, _, actions) in zip(spec['roots'], trajectories, strict=True):
        digest = sha256()
        for state in states:
            digest.update(bytes.fromhex(state['integration_sha256']))
            digest.update(bytes.fromhex(state['observation_sha256']))
        windows = []
        for end in range(6, len(states), 6):
            start = end - 6
            progress = states[start]['dxy_m'] - states[end]['dxy_m']
            sign = 'positive' if progress >= .001 else 'negative' if progress <= -.001 else 'neutral'
            windows.append(dict(start=start, end=end, progress_m=progress, sign=sign))
        roots.append(dict(root_id=planned['root_id'], cap=planned['max_controls'],
                          controls=len(actions), states=len(states), boundary_sha256=digest.hexdigest(),
                          signs=dict(Counter(w['sign'] for w in windows)), windows=windows))
    return dict(status='ORIGINAL_PREFIX_LABELS_VERIFIED', contract_id=spec['contract_id'],
                source=spec['source']['compute'], archive=proof(raw), roots=roots,
                new_controls=0, new_policy_queries=0)


def run(output, proxy):
    spec, _, _ = load()
    receipt = read(ORIGINAL / 'ARCHIVE_ACCEPTANCE.json')
    remote = 'gdrive:doastra-ab-b-20261110/' + receipt['uploaded']['name']
    env = dict(os.environ, HTTP_PROXY=proxy, HTTPS_PROXY=proxy)
    process = subprocess.run(['rclone', 'cat', '--count', str(spec['source']['archive']['bytes'] + 1),
                              '--contimeout', '10s', '--timeout', '30s', '--retries', '1',
                              '--low-level-retries', '1', remote], env=env, timeout=65, capture_output=True)
    require(process.returncode == 0, 'bounded original-archive retrieval failed')
    result = summarize(spec, process.stdout)
    write(output, result)
    for root in result['roots']:
        print(root['root_id'], root['controls'], root['signs'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--proxy', default='http://127.0.0.1:1089')
    args = parser.parse_args()
    run(args.output, args.proxy)
