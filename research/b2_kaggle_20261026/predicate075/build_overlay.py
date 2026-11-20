"""Build an exclusive-create offline source capsule; never execute a worker."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/b2_kaggle_20261026/predicate075/capsule'
OLD = ROOT / 'research/b2_kaggle_20261026/hold006/worker.py'
RECEIPT = ROOT / 'reports/b2_kaggle_20261026/predicate074/REGRESSION.json'
EXPECTED = 'e5d3f71e32e3d2350f30d33b1090ee30386e9f13cfa8b262fb099850dd87fa76'

HELPERS = '''def python_value(value):
    if isinstance(value, (list, tuple)):
        return [python_value(item) for item in value]
    if hasattr(value, 'tolist'):
        return python_value(value.tolist())
    return value


def evidence_value(value):
    # Evidence-only encoding; NEVER pass this representation to predicates.
    value = python_value(value)
    if isinstance(value, list):
        return [evidence_value(item) for item in value]
    if type(value) is float and not math.isfinite(value):
        return {'__nonfinite_float__': 'nan' if math.isnan(value) else
                '+inf' if value > 0 else '-inf'}
    return value


def observed_diagnostic(history, spec, store, prefix, accepted_step):
    store.append(prefix+'POST_STEP_TRUTH.jsonl', {
        'schema': 'b2.post_step_truth.v1', 'accepted_step': accepted_step,
        'stage': 'before_predicate',
        'truth': {key: evidence_value(history[key][-1])
                  if key in history and history[key] else {'__missing__': True}
                  for key in (*FIELDS, 'time')}})
    return diagnostic(history, spec)


'''


def source():
    data = OLD.read_bytes()
    receipt = json.loads(RECEIPT.read_text(encoding='utf-8'))
    if receipt['source_hashes']['worker'] != EXPECTED or hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError('EXACT_074_WORKER_SHA_REQUIRED')
    text = data.decode('utf-8-sig')
    changes = [
        ('def diagnostic(history, spec):', HELPERS+'def diagnostic(history, spec):'),
        ("v.tolist() if hasattr(v, 'tolist') else v", 'python_value(v)'),
        ('                        diag = diagnostic(history, spec)',
         '                        diag = observed_diagnostic(history, spec, store, prefix, env.step_count)'),
        ('def execute(run, *, mode, resume=False, binding_path=None, fake_factory=None):',
         'def execute(run, *, mode, resume=False, binding_path=None, fake_factory=None):\n'
         "    raise RuntimeError('OFFLINE_CAPSULE_NOT_LAUNCH_READY_NEW_FREEZE_REQUIRED')"),
        ("'manifest.json', 'INITIAL.json', 'PROPOSALS.jsonl', 'ACCEPTED_STEPS.jsonl']",
         "'manifest.json', 'INITIAL.json', 'PROPOSALS.jsonl', 'ACCEPTED_STEPS.jsonl', 'POST_STEP_TRUTH.jsonl']"),
    ]
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError('PATCH_ANCHOR_NOT_UNIQUE:'+old)
        text = text.replace(old, new)
    compile(text, '<offline capsule>', 'exec')
    return text


def build():
    worker = source().encode('utf-8')
    # Fixed child only, exclusive-create: no arbitrary output and no overwrite.
    OUT.mkdir(exist_ok=False)
    (OUT/'worker.py').write_bytes(worker)
    manifest = dict(schema='b2.offline_source_capsule.v1', execution_ready=False,
        old_worker_sha256=EXPECTED, worker_sha256=hashlib.sha256(worker).hexdigest(),
        builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        basis_receipt_sha256=hashlib.sha256(RECEIPT.read_bytes()).hexdigest(),
        status='OFFLINE_ONLY_NEW_FREEZE_AND_BINDINGS_REQUIRED',
        copied_tree=False, native_calls=0, network_calls=0,
        original_run='UNKNOWN_NO_REPLAY_UNCHANGED',
        changes=['recursive value conversion', 'post-step evidence before predicate',
                 'include evidence in future unit commit hashes', 'offline execution guard'],
        unchanged=['plan', 'budgets', 'action', 'teacher', 'native environment', 'old files'],
        boundary='Fresh revision must rebind HERE/PROJECT, freeze, admission and run scope. This source capsule is not a launch package.')
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
