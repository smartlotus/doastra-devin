"""Recheck only the already downloaded three ACT output inventories. No network."""
import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'reports/project_status_20261028/act_evidence_successor001'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base = ROOT / '.runtime/act_private_reconcile_20261028'
    inventory = json.loads((base / 'RECONCILIATION.json').read_bytes())
    result = dict(observed_epoch=time.time(), provider_observation_epoch=inventory['epoch'],
        provider_calls=0, automatic_replay=False, kernels={})
    for generation, (name, entry) in zip(('launch004', 'launch005', 'launch006'), inventory['kernels'].items()):
        files = []
        for item in entry['files']:
            path = base / item['path']
            actual = dict(bytes=path.stat().st_size, sha256=sha(path))
            if actual != {key: item[key] for key in actual}:
                raise ValueError('Collected output differs from readback inventory')
            files.append(dict(path=item['path'], **actual))
        logs = [base / item['path'] for item in entry['files'] if item['path'].endswith(name + '.log')]
        events = json.loads(logs[0].read_bytes())
        markers = []
        for label in ('RuntimeError: CHILD_FAILURE; UNKNOWN_NO_REPLAY_NOT_PROVIDER_RELEASE',
                      'RuntimeError: STOP; UNKNOWN_NO_REPLAY_NOT_PROVIDER_RELEASE',
                      'SystemExit: 1'):
            times = [event['time'] for event in events if label in event.get('data', '')]
            if times:
                markers.append(dict(marker=label, first_seconds=min(times), occurrences=len(times)))
        state = ROOT / 'reports/act_continuation_20261027/recovery351/deployment003' / generation
        frozen = json.loads((state / 'FROZEN.json').read_bytes())
        notebook = state / 'notebook.ipynb'
        notebook_sha = sha(notebook)
        if notebook_sha != frozen['notebook_sha256']:
            raise ValueError('Historical frozen notebook differs')
        source = '\n'.join(''.join(c['source']) for c in json.loads(notebook.read_bytes())['cells'] if c['cell_type'] == 'code')
        exits = [json.loads((base / item['path']).read_bytes()) for item in entry['files']
                 if item['path'].endswith('ENTRY_EXIT.json')]
        result['kernels'][generation] = dict(provider_status=entry['provider_status'],
            ref=entry['ref'], files=files, marker_observations=markers,
            frozen_notebook_sha256=notebook_sha, frozen_notebook_matches=True,
            notebook_check_true='check=True' in source, notebook_check_false='check=False' in source,
            provider_release_confirmed=[row['provider_release_confirmed'] for row in exits],
            recovered_private_log_names=[Path(item['path']).name for item in entry['files']
                                         if 'private.log' in item['path']])
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / 'RAW_VERIFICATION.json').open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(dict(status='THIRTEEN_LOCAL_OBJECT_HASHES_AND_THREE_FROZEN_NOTEBOOKS_VERIFIED',
                         provider_calls=0, automatic_replay=False)))


if __name__ == '__main__':
    main()
