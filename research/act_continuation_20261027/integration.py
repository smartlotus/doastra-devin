"""Source-bound ACT005 integration, with no experiment admission or provider calls.

The embedded hook is executable independently of the old package import layout.
The generated notebook is intentionally blocked: ACT004 exposure is unresolved.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'reports/act_eval_suffix_kaggle_20261026/prospective_mainline004_prefix_order/prepared005/notebook.ipynb'
OLD_SHA = '6a331857196637c28a7872b89680d22378b9ec12a6e15aa1fd351b42e01490c4'
INNER = ROOT / 'research/act_eval_suffix_kaggle_20261026/prospective_mainline005_diagnostics/diagnostics.py'
INNER_SHA = '645f42ba2313ad7248198198a02d4ce627fdd0b22db48e37935dbb872e918377'
OUTER = ROOT / 'research/act_eval_suffix_kaggle_20261026/prospective_mainline004_prefix_order/diagnostics.py'
OUTER_SHA = '26c91f2b52c89b15d8532449c49346c8d821c68a35be1fc7f6853dd894c3e3f6'
REPORT = ROOT / 'reports/act_continuation_20261027'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, expected):
    raw = Path(path).read_bytes()
    if sha(raw) != expected:
        raise ValueError('Bound original bytes differ')
    return raw


def original_payload():
    notebook = json.loads(pinned(OLD, OLD_SHA))
    tree = ast.parse(''.join(notebook['cells'][0]['source']))
    assignments = [n for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'payload' for t in n.targets)]
    if len(assignments) != 1:
        raise ValueError('One literal original payload required')
    return ast.literal_eval(assignments[0].value)


def hook_source():
    """Embed exact original collectors; call inner even when outer fails."""
    inner = pinned(INNER, INNER_SHA).decode('utf8')
    outer = pinned(OUTER, OUTER_SHA).decode('utf8')
    code = 'import hashlib\n'
    for name, source, expected in (('inner', inner, INNER_SHA), ('outer', outer, OUTER_SHA)):
        code += f'_{name}_source={source!r}\n'
        code += f'if hashlib.sha256(_{name}_source.encode()).hexdigest() != {expected!r}: raise ValueError("Diagnostic source differs")\n'
        code += f'_{name}={{"__name__":"act_bound_{name}_diagnostics"}}\n'
        code += f'exec(compile(_{name}_source,"{name}_diagnostics.py","exec"),_{name})\n'
    code += '''def entry(original_entry, payload, started, output):
    def with_outer(payload, started):
        return _outer['run'](original_entry, payload, started, output)
    return _inner['after'](with_outer, payload, started, output)
'''
    compile(code, 'act_bound_diagnostics.py', 'exec')
    return code


def blocked_notebook():
    # No original grant, endpoint or runnable evaluation payload is copied.
    # Diagnostics run in finally on a future admitted entry; this draft never
    # invokes bootstrap, qualification, model construction or provider methods.
    code = hook_source() + '\nraise RuntimeError("ACT004_EXPOSURE_UNRESOLVED_NO_LAUNCH")\n'
    return dict(nbformat=4, nbformat_minor=5, metadata={}, cells=[dict(
        cell_type='code', id='act005-integration', metadata={}, execution_count=None,
        outputs=[], source=code.splitlines(keepends=True))])


def prepare(target):
    target = Path(target).resolve()
    target.relative_to(REPORT.resolve())
    payload = original_payload()
    hook = hook_source()
    target.mkdir(parents=True, exist_ok=False)
    hook_bytes = hook.encode('utf8')
    hook_path = target / 'bound_diagnostics.py'
    hook_path.write_bytes(hook_bytes)
    if hook_path.read_bytes() != hook_bytes:
        raise ValueError('Written diagnostic hook differs')
    (target / 'notebook.DRAFT.ipynb').write_text(json.dumps(blocked_notebook(), indent=2)+'\n', encoding='utf8')
    result = dict(status='DIAGNOSTIC_INTEGRATED_NOT_ADMITTED', launch_allowed=False,
        original_notebook_sha256=OLD_SHA, inner_sha256=INNER_SHA, outer_sha256=OUTER_SHA,
        hook_sha256=sha(hook_path.read_bytes()), original_worker_base=payload['config']['worker_base'],
        source_packet_sha256=payload['source_packet']['sha256'],
        next_legal_case=None, qualification_remaining_authorized=0,
        old_scientific_budget_changed=False, old_sources_modified=False,
        provider_calls=0, model_calls=0, native_calls=0)
    (target / 'BINDING.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output)))
