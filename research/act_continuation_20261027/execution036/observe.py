"""ACT-only isolated reuse of the existing bounded read-only observer."""
import argparse
import importlib.util
import copy
import hashlib
import json
import re
from pathlib import Path
from .root import ROOT, BASE, KERNEL


def normalize_notebook(value):
    """Only normalize Jupyter's equivalent string/list cell source encodings."""
    result = copy.deepcopy(value)
    if not isinstance(result, dict) or not isinstance(result.get('cells'), list):
        raise ValueError('Notebook cells required')
    for cell in result['cells']:
        source = cell.get('source')
        if isinstance(source, list) and all(isinstance(line, str) for line in source):
            cell['source'] = ''.join(source)
        elif not isinstance(source, str):
            raise ValueError('Invalid notebook cell source')
    return result


def verify_source(source, submission, notebook):
    meta = source['metadata']; ref = submission['ref'].removeprefix('/code/')
    if (meta['id'], meta['currentVersionNumber'], meta['ref'].removeprefix('/code/'), meta.get('isPrivate')) != (submission['kernelId'], 1, ref, True):
        raise ValueError('Original returned provider identity/privacy changed')
    actual = json.loads(source['blob']['source'])
    if normalize_notebook(actual) != normalize_notebook(notebook):
        raise ValueError('Provider notebook differs beyond cell source encoding')
    return dict(comparison='ALL_NOTEBOOK_FIELDS_EQUAL_AFTER_CELL_SOURCE_JOIN',
                provider_byte_identity_claimed=False, kernel_id=submission['kernelId'], version=1, ref=ref)


def reconciliation_byte_proof(base=BASE):
    """Return an append-only correction proposal; read-only, no provider calls.

    The immutable INTENT remains the authority for raw notebook bytes. The
    legacy reconciliation hash is accepted only as the exact UTF-8 universal-
    newline transformation, not as arbitrary JSON/source equivalence.
    """
    base=Path(base); operation=base/'submission'
    raw=(base/'rendered/act019_cloud026.ipynb').read_bytes()
    intent_raw=(operation/'INTENT.json').read_bytes()
    binding_raw=(operation/'RECONCILED_BINDING.json').read_bytes()
    intent=json.loads(intent_raw);binding=json.loads(binding_raw)
    digest=hashlib.sha256(raw).hexdigest()
    normalized=raw.decode('utf8').replace('\r\n','\n').replace('\r','\n').encode('utf8')
    text_digest=hashlib.sha256(normalized).hexdigest()
    if digest!=intent['notebook_sha256']:
        raise ValueError('Immutable INTENT raw notebook bytes changed')
    if digest==binding['notebook_sha256'] or text_digest!=binding['notebook_sha256']:
        raise ValueError('Legacy hash must match only the exact newline transformation')
    return dict(schema='ACT036_RECONCILED_BYTE_IDENTITY037_V1',
        original_intent_file_sha256=hashlib.sha256(intent_raw).hexdigest(),
        original_reconciled_binding_file_sha256=hashlib.sha256(binding_raw).hexdigest(),
        raw_notebook_sha256=digest,utf8_universal_newline_sha256=text_digest,
        legacy_notebook_sha256_meaning='UTF8_UNIVERSAL_NEWLINE_NOT_RAW_BYTES',
        original_records_unchanged=True,provider_byte_identity_claimed=False)


def reconciled(base=BASE):
    """Recheck original local evidence; the receipt's prose is not a verifier."""
    base = Path(base); operation = base/'submission'
    read = lambda path: json.loads(Path(path).read_bytes())
    binding = read(operation/'RECONCILED_BINDING.json')
    submission = read(operation/'ACTUAL_SAVE_RESPONSE.json')
    intent = read(operation/'INTENT.json')
    ref = submission['ref'].removeprefix('/code/')
    if not re.fullmatch(r'lotus30/[a-z0-9][a-z0-9-]*', ref): raise ValueError('Actual account ref required')
    if (type(submission['kernelId']) is not int or submission['kernelId'] <= 0
            or type(submission['versionNumber']) is not int or submission['versionNumber'] != 1):
        raise ValueError('Original first-version returned identity required')
    if (binding.get('status') != 'ACTUAL_RETURNED_ID_SOURCE_VERIFIED'
            or binding.get('requested_ref') != KERNEL or intent.get('ref') != KERNEL
            or binding.get('actual_ref') != ref or binding.get('kernel_id') != submission['kernelId']
            or binding.get('version') != 1 or binding.get('automatic_resubmit') is not False
            or binding.get('original_unknown_retained') is not True):
        raise ValueError('Original reconciliation binding required')
    raw = (base/'rendered/act019_cloud026.ipynb').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != intent['notebook_sha256']:
        raise ValueError('Original local notebook bytes changed')
    if digest != binding['notebook_sha256']:
        proof=read(operation/'RECONCILED_BYTE_IDENTITY037.json')
        if proof != reconciliation_byte_proof(base):
            raise ValueError('Exact append-only byte identity correction required')
    notebook = json.loads(raw)
    verify_source(read(operation/'RECONCILE_SOURCE.json'), submission, notebook)
    return submission, notebook


def configured(*, submission=None, notebook=None):
    path = ROOT/'research/b1_objective017_deployment/observe.py'
    # Package-qualified name preserves the original relative imports without
    # mutating the module used by concurrent B1 owners.
    spec = importlib.util.spec_from_file_location('research.b1_objective017_deployment._act036_observer', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.KERNEL = KERNEL if submission is None else submission['ref'].removeprefix('/code/')
    module.OUTPUT_CODE = module.OUTPUT_CODE.replace(
        "r'^b1_objective017/(RESULTS[.]tar|ARCHIVE[.]json|PROVIDER_CLOCK[.]json|CLOSEOUT_CLOCK[.]json|NOTEBOOK_TERMINAL[.]json|NOTEBOOK_FAILURE[.]json|ENVIRONMENT_EVIDENCE_FAILURE[.]json|environment_evidence/[^/]+)$'",
        "r'^act019_results026/(CLOCK[.]json|FAILURE[.]json|CLOSEOUT_FAILURE[.]json|NOTEBOOK_TERMINAL[.]json|results/(ROWS[.]jsonl|EVENTS[.]jsonl|ERRORS[.]jsonl|TERMINAL[.]json|CHILD_RETURN[.]json|EXIT_UNCONFIRMED[.]json|INPUT_RESOLUTION[.]json|DATA_RESTORE[.]json|SETUP[.]log|WORKER[.]log|INVENTORY[.]json))$'")
    if 'b1_objective017/' in module.OUTPUT_CODE: raise ValueError('OBSERVER_OUTPUT_ADAPTER_DRIFT')
    if submission is not None:
        original_operation = module.operation
        def operation(code, args, deadline, **kwargs):
            result = original_operation(code, args, deadline, **kwargs)
            if code == module.SOURCE_CODE:
                verify_source(result, submission, notebook)
            return result
        module.operation = operation
    return module


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--destination', required=True)
    a = p.parse_args()
    submission, notebook = reconciled()
    configured(submission=submission, notebook=notebook).observe(
        BASE/'submission/ACTUAL_SAVE_RESPONSE.json', BASE/'submission/DISPATCH_CLOCK.json', Path(a.destination))
