"""Run the frozen Objective017 pair acceptance against retrieved attempt 002 output.

Offline by design: every provider fact arrives as a file written by observe002. This
calls the module's own ``accept``, which re-verifies provider identity, the executable
notebook bytes, the archive receipt, every member hash, the pair operation counts and
the independent train-only targets before producing a decision. Nothing here submits,
retries, stops or replays anything, and a rejection is a result, not a prompt to widen
a threshold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.b1_exposure_screen_20261025.worker import write_new
from research.b1_objective017_deployment.accept import accept
from research.b1_objective017_deployment.packet import ROOT
from research.b1_objective017_deployment.revision002 import host002
from research.b1_objective017_deployment.targets import load_targets

CONTRACT = ROOT / 'reports/project_status_20261028/b1_objective017/CONTRACT_CANDIDATE.json'
DATA_ROOT = ROOT / '.runtime/b1_exposure_screen_20261025/staged_training001'
NOTEBOOK = ROOT / ('reports/project_status_20261029/revision002/'
                   'objective017_pair002_lifecycle001.ipynb')


def locate(retrieval: Path):
    """Find the directory that holds ARCHIVE.json beside RESULTS.tar."""
    hits = [p.parent for p in Path(retrieval).rglob('ARCHIVE.json')]
    if len(hits) != 1:
        raise ValueError('Expected exactly one archive receipt directory, found %d' % len(hits))
    if not (hits[0] / 'RESULTS.tar').is_file():
        raise ValueError('Archive receipt found without RESULTS.tar; retrieval is incomplete')
    return hits[0]


def run(retrieval: Path, output: Path):
    retrieval, output = Path(retrieval), Path(output)
    returned = json.loads((retrieval / 'RETURN.json').read_bytes())
    if returned['status'] != 'OUTPUT_RETRIEVED_AUDIT_AND_RELEASE_PENDING':
        raise ValueError('Retrieval is not complete; acceptance refused: ' + returned['status'])
    contract = json.loads(CONTRACT.read_bytes())
    schedule = ROOT / contract['schedule']['path']
    if not (DATA_ROOT / 'cubeplace_contract.json').is_file():
        raise ValueError('Original staged training root is absent')
    root = locate(retrieval)
    targets = load_targets(schedule, DATA_ROOT, contract)
    decision = accept(root, schedule, DATA_ROOT, CONTRACT, NOTEBOOK,
                      retrieval / 'SOURCE.json', retrieval / 'TERMINAL.json',
                      host002.LIFECYCLE / 'SAVE_RESPONSE.json')
    output.mkdir(parents=True, exist_ok=True)
    record = {'schema': 'doastra.b1.objective017.accept002.v1',
              'attempt': 'pair002', 'kernel_id': 141517804, 'version': 1,
              'candidate_id': host002.CANDIDATE,
              'notebook_sha256': json.loads((host002.LIFECYCLE / 'HOST_BINDING.json')
                                            .read_bytes())['notebook_sha256'],
              'data_bytes_read_by_targets': None,
              'decision': decision,
              'automatic_replay': False, 'release_verified': False,
              'provider_status': returned['provider_status_at_read']}
    write_new(output / 'ACCEPTANCE002.json', record)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieval', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.retrieval, args.output), indent=2, sort_keys=True, default=str))
