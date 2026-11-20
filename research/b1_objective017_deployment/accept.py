"""Offline pair acceptance from provider-bound output; never replay training."""
import argparse
import hashlib
import json
from pathlib import Path

from .readback import audit
from .targets import load_targets
from research.b1_objective_pair_20261028.entry import load_contract
from research.b1_exposure_screen_20261025.provider_readback import code_identity


def accept(output, schedule, dataset, contract_path, notebook, provider_source, provider_terminal, submission):
    output = Path(output)
    contract = load_contract(contract_path)
    local_notebook = Path(notebook).read_bytes()
    source = json.loads(Path(provider_source).read_bytes())
    terminal = json.loads(Path(provider_terminal).read_bytes())
    meta = source['metadata']
    submitted = json.loads(Path(submission).read_bytes())
    expected = (submitted['kernelId'], submitted['versionNumber'])
    if expected[1] != 1 or type(expected[0]) is not int:
        raise ValueError('Original first-version submission required')
    if (meta['id'], meta['currentVersionNumber']) != expected:
        raise ValueError('Provider differs from original submission')
    if terminal['ref'].removeprefix('/code/') != submitted['ref'].removeprefix('/code/'):
        raise ValueError('Provider reference differs from submission')
    if (meta['id'], meta['currentVersionNumber']) != (terminal['kernel_id'], terminal['version']):
        raise ValueError('Provider identity mismatch')
    if terminal['version'] != 1 or terminal['provider']['status'].upper() != 'COMPLETE':
        raise ValueError('Exact first-version COMPLETE required')
    if code_identity(json.loads(local_notebook)) != code_identity(json.loads(source['blob']['source'])):
        raise ValueError('Provider code differs')
    clock = json.loads((output/'PROVIDER_CLOCK.json').read_bytes())
    if clock['candidate_id'] != contract['candidate_id']:
        raise ValueError('Output candidate differs')
    if any((output/name).exists() for name in ('NOTEBOOK_FAILURE.json', 'ENVIRONMENT_EVIDENCE_FAILURE.json')):
        raise ValueError('Notebook lifecycle failed')
    terminal_notebook = json.loads((output/'NOTEBOOK_TERMINAL.json').read_bytes())
    if terminal_notebook['status'] != 'ARCHIVED_NOT_PROVIDER_ACCEPTED' or terminal_notebook['elapsed_seconds'] > 2400:
        raise ValueError('Notebook incomplete or over budget')
    evidence = output/'environment_evidence'
    inventory = json.loads((evidence/'INVENTORY.json').read_bytes())
    if not {'READY.json', 'DEPENDENCIES.json', 'ASSETS.json'} <= set(inventory) or 'FAILED.json' in inventory:
        raise ValueError('Environment preparation not proven')
    for name, expected in inventory.items():
        if Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Unsafe environment receipt')
        if hashlib.sha256((evidence/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Environment evidence differs')
    result = audit(output, schedule, load_targets(schedule, dataset, contract), contract)
    result.update(provider_identity_verified=True,
                  notebook_sha256=hashlib.sha256(local_notebook).hexdigest(),
                  kernel_id=meta['id'], version=1,
                  status='PAIRED_FIT_AUDITED_HOST_CLOSURE_AND_RELEASE_NOT_CERTIFIED')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'schedule', 'dataset', 'contract', 'notebook', 'provider-source', 'provider-terminal', 'submission', 'receipt'):
        p.add_argument('--'+name, required=True)
    a = p.parse_args()
    result = accept(a.output, a.schedule, a.dataset, a.contract, a.notebook, a.provider_source, a.provider_terminal, a.submission)
    with Path(a.receipt).open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
