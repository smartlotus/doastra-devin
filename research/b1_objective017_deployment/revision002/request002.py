"""Objective017 attempt 002 request identity; offline, no provider call.

Attempt 001 is a consumed, closed transaction. Its journal
``.runtime/b1_objective017_deployment/host091/objective017-pair001`` binds, in
``HOST_BINDING.json`` and ``INTENT.json``, the frozen string
``request.KERNEL = 'lotus30/doastra-b1-objective017-pair001'`` plus the
notebook hash. Nothing in this module edits, rebinds or re-derives that value:
the shared ``request`` module is imported read-only and reused, and attempt 002
carries its own title, its own derived slug and its own lifecycle directory.

Reused unchanged (imported, never copied): ``request.prepare`` (packet
verification, full private-overlay readback check and the reviewed-code AST
gate, which itself pins ``notebook.CODE/BOOTSTRAP/ENV_SHA``), ``request.INPUTS``,
``request.sdk_request``, ``overlay.REF/BASE`` and the journal's ``normalize_ref``.
"""
import json
from pathlib import Path
import re

from research.b1_objective017_deployment import request as request001
from research.b1_objective017_deployment.overlay import BASE, REF
from research.b1_remaining_kaggle_20261025.provider_lifecycle import normalize_ref

# The frozen attempt 001 identity, spelled out here so a silent edit of the
# shared module fails this tripwire instead of quietly invalidating attempt 001.
FROZEN_KERNEL_001 = 'lotus30/doastra-b1-objective017-pair001'
FROZEN_TITLE_001 = 'Doastra B1 Objective017 Uniform vs dx4 Pair001'
FROZEN_DERIVED_001 = 'lotus30/doastra-b1-objective017-uniform-vs-dx4-pair001'
PAIR001_JOURNAL = BASE/'host091'/'objective017-pair001'

# ---------------------------------------------------------------------------
# Attempt 002 title and the slug Kaggle will actually give it.
#
# DERIVATION RULE (inferred from exactly one observation, see LIMITS.md):
# Kaggle builds a kernel slug from its TITLE by lower-casing the title and
# replacing each run of whitespace with a single '-'. The metadata id and the
# request's ``slug`` field are then irrelevant to the saved ref, which is why
# attempt 001's declared 'lotus30/doastra-b1-objective017-pair001' could never
# equal the provider response.
#
# EVIDENCE, observed 2026-10-29T21:32+08 (reports/project_status_20261029/
# root_continuation003/B1_OBJECTIVE017_SUBMISSION_001.json and the attempt 001
# journal's own SAVE_RESPONSE.json):
#   title      'Doastra B1 Objective017 Uniform vs dx4 Pair001'
#   slug given 'doastra-b1-objective017-uniform-vs-dx4-pair001'  (kernel 141511588 v1)
#   declared   'lotus30/doastra-b1-objective017-pair001'         (never matched)
# Applying the rule to that title reproduces the observed slug character for
# character, and ``verify_derivation_rule()`` re-checks that at import time
# against three independent records, so the rule is stated and tested, not
# guessed. Any character class outside [A-Za-z0-9 ] is refused rather than
# extrapolated, because no observation covers it.
# ---------------------------------------------------------------------------
TITLE_002 = 'Doastra B1 Objective017 Uniform vs dx4 Pair002'
SAFE_TITLE = re.compile(r'[A-Za-z0-9 ]+')


def derive_slug(title):
    """Return the slug Kaggle is expected to derive from ``title``.

    Refuses titles whose transformation has never been observed, instead of
    guessing how the provider treats punctuation or repeated separators.
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError('Non-empty kernel title required')
    if not SAFE_TITLE.fullmatch(title):
        raise ValueError('Title uses a character class with no derivation evidence: ' + title)
    return '-'.join(title.lower().split())


def derive_ref(title, account='lotus30'):
    """Attempt-002-shaped private kernel ref derived from a title."""
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', account):
        raise ValueError('Unexpected Kaggle account spelling')
    ref = account + '/' + derive_slug(title)
    return normalize_ref(ref)


KERNEL = derive_ref(TITLE_002)
SLUG = KERNEL.split('/', 1)[1]

# Scientific fields that attempt 002 must carry unchanged from attempt 001.
INPUTS = list(request001.INPUTS)
EXPECTED_FIELDS = {
    'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
    'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False,
    'session_timeout_seconds': 2400, 'machine_shape': 'NvidiaTeslaT4',
    'dataset_data_sources': INPUTS,
}


def verify_derivation_rule():
    """Check the derivation rule against the attempt 001 evidence; make no call."""
    evidence = {}
    # 1. the constant recorded beside the frozen KERNEL when attempt 001 was
    #    closed out (request.ACTUAL_DERIVED_SLUG).
    if request001.KERNEL != FROZEN_KERNEL_001:
        raise ValueError('Attempt 001 frozen KERNEL constant changed')
    if request001.ACTUAL_DERIVED_SLUG != FROZEN_DERIVED_001:
        raise ValueError('Attempt 001 recorded derived slug changed')
    if derive_slug(FROZEN_TITLE_001) != FROZEN_DERIVED_001.split('/', 1)[1]:
        raise ValueError('Derivation rule does not reproduce attempt 001 evidence')
    evidence['recorded_constant'] = request001.ACTUAL_DERIVED_SLUG
    # 2. the provider response the closed attempt 001 journal actually holds.
    response = json.loads((PAIR001_JOURNAL/'SAVE_RESPONSE.json').read_bytes())
    if normalize_ref(response['ref']) != FROZEN_DERIVED_001:
        raise ValueError('Attempt 001 saved response ref differs from the recorded slug')
    if derive_slug(FROZEN_TITLE_001) != normalize_ref(response['ref']).split('/', 1)[1]:
        raise ValueError('Derivation rule does not reproduce the saved provider ref')
    evidence['provider_response'] = {'ref': normalize_ref(response['ref']),
                                     'kernel_id': response['kernelId'],
                                     'version': response['versionNumber']}
    # 3. the title attempt 001 really sent, read out of the shared module text,
    #    so this module cannot invent a title that flatters the rule.
    shared = Path(request001.__file__).read_text(encoding='utf-8')
    if repr(FROZEN_TITLE_001) not in shared or repr(FROZEN_KERNEL_001) not in shared:
        raise ValueError('Attempt 001 title/kernel are not the text recorded in request.py')
    evidence['shared_module'] = str(Path(request001.__file__))
    # 4. attempt 002 must not land on attempt 001's identities.
    if KERNEL in (FROZEN_KERNEL_001, FROZEN_DERIVED_001):
        raise ValueError('Attempt 002 slug collides with the consumed attempt 001 kernel')
    if TITLE_002 == FROZEN_TITLE_001:
        raise ValueError('Attempt 002 reuses the attempt 001 title')
    evidence['derived_attempt_002'] = {'title': TITLE_002, 'slug': SLUG, 'kernel': KERNEL}
    return evidence


DERIVATION_EVIDENCE = verify_derivation_rule()


def assert_executable_structure(notebook_json):
    """Refuse the exact notebook shape Kaggle's papermill runner aborted on.

    Attempt 001 died in 14.16 GPU seconds with
    ``ValueError: No kernel name found in notebook and no override provided``
    because the generated notebook carried an empty metadata object; nbformat
    minor 5 additionally requires a stable id per cell. The shared gate compares
    only the parsed AST of code cells and so cannot see either defect.
    """
    if not isinstance(notebook_json, dict):
        raise ValueError('Notebook must be a JSON object')
    if notebook_json.get('nbformat') != 4:
        raise ValueError('Notebook nbformat 4 required')
    minor = notebook_json.get('nbformat_minor')
    if not isinstance(minor, int) or minor < 0:
        raise ValueError('Notebook nbformat_minor required')
    metadata = notebook_json.get('metadata')
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError('Notebook metadata is empty; papermill cannot resolve a kernel')
    kernelspec = metadata.get('kernelspec')
    if not isinstance(kernelspec, dict) or not kernelspec.get('name'):
        raise ValueError('Notebook metadata carries no kernelspec name; attempt 001 failure mode')
    if kernelspec['name'] != 'python3':
        raise ValueError('Unexpected kernelspec name: ' + str(kernelspec['name']))
    language_info = metadata.get('language_info')
    if not isinstance(language_info, dict) or not language_info.get('name'):
        raise ValueError('Notebook metadata carries no language_info name')
    cells = notebook_json.get('cells')
    if not isinstance(cells, list) or not cells:
        raise ValueError('Notebook has no cells')
    for index, cell in enumerate(cells):
        if not isinstance(cell, dict) or cell.get('cell_type') not in ('code', 'markdown'):
            raise ValueError('Unknown cell at index ' + str(index))
        if minor >= 5 and not (isinstance(cell.get('id'), str) and cell['id']):
            raise ValueError('Cell lacks a stable id at nbformat minor ' + str(minor))
    if not any(cell['cell_type'] == 'code' for cell in cells):
        raise ValueError('Notebook has no code cell')
    return {'kernelspec': kernelspec['name'], 'language_info': language_info['name'],
            'cells': len(cells), 'cell_ids': [cell['id'] for cell in cells] if minor >= 5 else None}


def prepare(notebook, readback):
    """Attempt 002 request fields: the unchanged 001 gate plus structure gates."""
    fields = request001.prepare(notebook, readback)
    if request001.KERNEL != FROZEN_KERNEL_001:
        raise ValueError('Frozen attempt 001 constant mutated during prepare')
    observed = {name: fields.get(name) for name in EXPECTED_FIELDS}
    if observed != EXPECTED_FIELDS:
        raise ValueError('Attempt 002 must carry the pinned scientific fields unchanged')
    if REF + '/1' not in fields['dataset_data_sources']:
        raise ValueError('Published source overlay is not an input')
    # The gate is the point; the request dict stays field-for-field what the
    # shared gate produced apart from the attempt 002 identity, so Root's
    # no-retry SaveKernel adapter receives exactly the pinned field set.
    assert_executable_structure(json.loads(fields['text']))
    if fields['slug'] == KERNEL:
        raise ValueError('Attempt 002 would reuse the attempt 001 request slug')
    return dict(fields, slug=KERNEL, new_title=TITLE_002)


def sdk_request(fields):
    """Delegate to the shared SDK field pump; adds nothing and copies nothing."""
    return request001.sdk_request(fields)


if __name__ == '__main__':
    print(json.dumps(DERIVATION_EVIDENCE, indent=2))
