"""Compose reviewed ACT005 diagnostics into a NEW root-owned notebook before freeze.

No provider calls, credential handling, scope changes, inference or replay.
The original code cell remains exact source text executed in its original globals.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
from . import diagnostics

REVIEWED_SHA = '645f42ba2313ad7248198198a02d4ce627fdd0b22db48e37935dbb872e918377'
CLOSED_NONCE = '6b57606d-446b-49e6-bd75-93fcd75a2d6c'
CLOSED_REF = 'lotus30/act-mainline-prospective004-native/version/1'
OUTPUT = '/kaggle/working/act_worker005'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def instrument(document, *, nonce, endpoint):
    """Add a finally export without changing payload, budget, seeds or original cell.

    Must be called BEFORE the root freezes/hashes/submits the new notebook.
    This function does not confer admission or establish an unexposed case scope.
    """
    cells = [c for c in document['cells'] if c['cell_type'] == 'code']
    if len(cells) != 1:
        raise ValueError('Exactly one original code cell required')
    source = ''.join(cells[0]['source'])
    tree = ast.parse(source)
    assignments = [n for n in tree.body if isinstance(n, ast.Assign) and
                   any(isinstance(t, ast.Name) and t.id == 'payload' for t in n.targets)]
    if len(assignments) != 1:
        raise ValueError('One top-level literal payload required')
    payload = ast.literal_eval(assignments[0].value)
    context = payload['config']['context']
    if not nonce or not endpoint or (context['notebook_uuid'], context['endpoint']) != (nonce, endpoint):
        raise ValueError('Explicit new notebook identity does not match payload')
    if nonce == CLOSED_NONCE or endpoint == CLOSED_REF:
        raise ValueError('Closed004 identity cannot be replayed')
    if '_act005_' in source:
        raise ValueError('Notebook already instrumented')
    helper = Path(diagnostics.__file__).read_bytes()
    if digest(helper) != REVIEWED_SHA:
        raise ValueError('Reviewed diagnostics source differs')
    # Prebind the exact existing payload for diagnostics even if bootstrap fails early.
    # The original source still sets payload itself, and runs exactly once.
    code = 'import hashlib as _act005_hashlib\n'
    code += '_act005_source=' + repr(source) + '\n'
    code += 'assert _act005_hashlib.sha256(_act005_source.encode()).hexdigest()==' + repr(digest(source.encode())) + '\n'
    code += '_act005_helper=' + repr(helper.decode()) + '\n'
    code += 'assert _act005_hashlib.sha256(_act005_helper.encode()).hexdigest()==' + repr(REVIEWED_SHA) + '\n'
    code += '_act005_ns={"__name__":"act005_diagnostics"}\n'
    code += 'exec(compile(_act005_helper,"act005_diagnostics.py","exec"),_act005_ns)\n'
    code += '_act005_base=' + repr(payload['config']['worker_base']) + '\n'
    code += 'try:\n    exec(compile(_act005_source,"original_act_cell.py","exec"),globals())\n'
    code += 'finally:\n    try:\n        _act005_ns["collect"](_act005_base,' + repr(OUTPUT) + ')\n'
    code += '    except Exception:\n        print("ACT_WORKER_DIAGNOSTIC_EXPORT_FAILED")\n'
    compile(code, 'act005_composed_cell', 'exec')
    result = copy.deepcopy(document)
    cell = next(c for c in result['cells'] if c['cell_type'] == 'code')
    cell.update(source=code.splitlines(keepends=True), outputs=[], execution_count=None)
    return result, dict(schema='act005-notebook-composition.v1',
        original_cell_sha256=digest(source.encode()), diagnostics_sha256=REVIEWED_SHA,
        payload_sha256=digest(json.dumps(payload, sort_keys=True).encode()),
        notebook_uuid=nonce, endpoint=endpoint, original_cell_executions=1,
        scope_changed=False, provider_calls=0, submitted=False,
        scientific_counts='UNCHANGED_NOT_ACCEPTED_BY_DIAGNOSTICS')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--input-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--nonce', required=True)
    p.add_argument('--endpoint', required=True)
    args = p.parse_args()
    raw = args.input.read_bytes()
    if digest(raw) != args.input_sha256:
        raise ValueError('Original notebook bytes differ')
    value, receipt = instrument(json.loads(raw), nonce=args.nonce, endpoint=args.endpoint)
    encoded = (json.dumps(value, indent=2) + '\n').encode()
    with args.output.open('xb') as f:
        f.write(encoded)
    receipt.update(input_notebook_sha256=digest(raw), output_notebook_sha256=digest(encoded))
    with args.output.with_suffix('.COMPOSITION.json').open('x', encoding='utf8') as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
