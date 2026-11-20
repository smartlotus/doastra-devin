"""Publish the attempt 002 notebook with the ALREADY FIXED generator, offline.

Imports ``notebook.build`` instead of forking it: attempt 002 ships exactly the
generator Root repaired after the papermill ``No kernel name found in notebook``
abort, so this module adds no code cell content of its own. It then proves, by
assertion, the three things attempt 001 could not show:

1. ``metadata.kernelspec.name == 'python3'`` and ``metadata.language_info.name``;
2. every cell carries a non-empty stable id;
3. the emitted code AST equals the AST ``request002.prepare`` expects, i.e. the
   reviewed pair001 implementation, byte-for-byte the same program.

Nothing here contacts a provider; the packet and the existing private-overlay
readback receipt are read-only local inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from research.b1_objective017_deployment import notebook as notebook001
from research.b1_objective017_deployment import request as request001
from research.b1_objective017_deployment.notebook import BOOTSTRAP, CODE, ENV_SHA
from research.b1_objective017_deployment.overlay import BASE, REPORT
from research.b1_objective017_deployment.revision002 import request002
from research.b1_exposure_screen_20261025.provider_readback import code_identity

ROOT = Path(__file__).resolve().parents[3]
PACKET = BASE/'packet001'
# The only readback receipt that satisfies request.prepare's full-bytes gate
# today. Used here purely to prove the offline identity check; attempt 002's own
# submission still needs a fresh provider readback from Root (see READY.md).
READBACK = REPORT/'overlay002/READBACK.json'
OUTPUT_DIR = ROOT/'reports/project_status_20261029/revision002'
NOTEBOOK_NAME = 'objective017_pair002_lifecycle001.ipynb'
RECEIPT_NAME = 'NOTEBOOK_002_RECEIPT.json'


def expected_reviewed_source():
    """Rebuild the reviewed cell source the way the shared gate defines it."""
    binding_raw = (PACKET/'PAIR_BINDING.json').read_bytes()
    binding = json.loads(binding_raw)
    return ('BINDING_SHA=' + repr(hashlib.sha256(binding_raw).hexdigest()) + '\n'
            'CANDIDATE_ID=' + repr(binding['candidate_id']) + '\n'
            'ENV_SHA=' + repr(ENV_SHA) + '\n'
            'BOOTSTRAP=' + repr(BOOTSTRAP) + '\n' + CODE)


def prove(notebook_json, source):
    """Assertion set; returns the recorded evidence only when all of them hold."""
    proven = request002.assert_executable_structure(notebook_json)
    metadata = notebook_json['metadata']
    kernelspec = metadata['kernelspec']
    if kernelspec['name'] != 'python3':
        raise ValueError('kernelspec.name must be python3')
    if metadata['language_info']['name'] != 'python':
        raise ValueError('language_info.name must be python')
    if notebook_json['nbformat'] != 4 or notebook_json['nbformat_minor'] < 5:
        raise ValueError('nbformat 4 minor >= 5 required for cell ids')
    ids = [cell.get('id') for cell in notebook_json['cells']]
    if not ids or any(not isinstance(value, str) or not value for value in ids):
        raise ValueError('every cell needs a non-empty stable id')
    if ''.join(notebook_json['cells'][0]['source']) != source:
        raise ValueError('Published cell source differs from the generator output')
    compile(source, 'objective017-pair002', 'exec')
    expected = {'cells': [{'cell_type': 'code', 'source': expected_reviewed_source()}]}
    if code_identity(notebook_json) != code_identity(expected):
        raise ValueError('Notebook code AST is not the reviewed Objective017 implementation')
    return {'kernelspec': kernelspec, 'language_info': metadata['language_info'],
            'cells': len(notebook_json['cells']), 'cell_ids': ids,
            'gate_cell_ids': proven['cell_ids'],
            'code_ast_sha256': hashlib.sha256(
                json.dumps(code_identity(notebook_json)).encode()).hexdigest(),
            'code_cells': len(code_identity(notebook_json))}


def publish(output_dir=OUTPUT_DIR, name=NOTEBOOK_NAME):
    """Build through notebook.build into the reports directory; never overwrite."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir/name
    if destination.exists():
        # notebook.build opens exclusively, so re-verifying determinism needs a
        # scratch sibling inside this same directory, never the published file.
        sibling = output_dir/(name + '.selfcheck-' + str(os.getpid()))
        try:
            notebook001.build(PACKET, sibling)
            if sibling.read_bytes() != destination.read_bytes():
                raise ValueError('Published notebook is not what the fixed generator emits')
        finally:
            if sibling.exists():
                sibling.unlink()
    else:
        notebook001.build(PACKET, destination)
    raw = destination.read_bytes()
    notebook_json = json.loads(raw)
    evidence = prove(notebook_json, expected_reviewed_source())
    return {'notebook': str(destination), 'sha256': hashlib.sha256(raw).hexdigest(),
            'bytes': len(raw), **evidence}


def gate_proof(receipt=None):
    """Show request002.prepare accepts this notebook and refuses the 001 shape."""
    published = receipt or publish()
    fields = request002.prepare(published['notebook'], READBACK)
    if fields['slug'] != request002.KERNEL or fields['new_title'] != request002.TITLE_002:
        raise ValueError('Request identity is not the attempt 002 pair')
    pinned = {name: fields[name] for name in request002.EXPECTED_FIELDS}
    if pinned != request002.EXPECTED_FIELDS:
        raise ValueError('Scientific fields drifted from the pinned attempt 002 set')
    stale = BASE/'packet001/objective017_lifecycle002.ipynb'
    refused = None
    if stale.exists():
        try:
            request002.prepare(stale, READBACK)
        except ValueError as error:
            refused = str(error)
    if refused is None:
        raise ValueError('The kernelspec-less attempt 001 notebook must be refused')
    return {'accepted_slug': fields['slug'], 'accepted_title': fields['new_title'],
            'dataset_data_sources': fields['dataset_data_sources'],
            'stale_attempt_001_shape_refused': refused,
            'frozen_attempt_001_kernel_still': request001.KERNEL}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default=str(OUTPUT_DIR))
    args = parser.parse_args()
    built = publish(args.output_dir)
    receipt = {'schema': 'doastra.b1.objective017.revision002.notebook002.v1',
               'provider_calls': 0, 'built': built, 'gate': gate_proof(built),
               'derived_kernel': request002.KERNEL, 'derived_title': request002.TITLE_002,
               'derivation_evidence': request002.DERIVATION_EVIDENCE}
    target = Path(args.output_dir)/RECEIPT_NAME
    with target.open('w', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps({'notebook': built['notebook'], 'sha256': built['sha256'],
                      'receipt': str(target)}))
