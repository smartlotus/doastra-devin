"""Prospective-only cross-platform prefix validation; frozen inputs stay intact."""
import ast
import hashlib
from pathlib import Path

RESTORE_SHA = '51aea665aa9239c6342c4657419336ea7678fda4d33c27bdfa947435c402ca6e'
PRELOAD_SHA = 'fda54fd359c848e2e410fd68e383aebe73308b97097da12cbabf6257c93e22e9'


def canonical(plan):
    """Only metadata list order is immaterial; duplicate paths remain invalid."""
    rows = plan['metadata']
    if len({row['path'] for row in rows}) != len(rows):
        raise ValueError('Duplicate prefix metadata path')
    return dict(plan, metadata=sorted(rows, key=lambda row: row['path']))


def validate_plan(root, plan, original):
    root = Path(root).resolve()
    for row in plan['metadata']:
        original.asset(root, row)
    actual = original.prepare(root, root/plan['predecessor_run'], plan['contract'],
        plan['decision'], plan['predecessor_manifest'],
        plan['successor_manifest']['continuation_id'])
    if canonical(actual) != canonical(plan):
        raise ValueError('Restore plan or completed prefix changed')


def function(module, name, expected, replacements):
    source = Path(module.__file__).read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError('Original prefix source differs')
    nodes = [n for n in ast.parse(source).body
             if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise ValueError('One exact original function required')
    namespace = dict(vars(module), **replacements)
    tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(tree, str(module.__file__)+'::prefix_order004', 'exec'), namespace)
    return namespace[name]


def make_ensure(original_restore, original_preload):
    """Separate namespaces; no monkeypatch, source edit or old-plan rewrite."""
    validate = lambda root, plan: validate_plan(root, plan, original_restore)
    restore = function(original_restore, 'restore', RESTORE_SHA,
                       {'validate_plan': validate})
    return function(original_preload, 'ensure', PRELOAD_SHA,
                    {'validate_plan': validate, 'restore': restore})


def bootstrap_main(original_bootstrap, restore_callback, original_restore,
                   original_preload, bootstrap_tree, job_argv=None):
    """Use revision003's hash-checked restore injection plus exactly one prefix binding."""
    tree = bootstrap_tree(Path(original_bootstrap.__file__).read_bytes())
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               and node.module == 'research.act_eval_resume_20261024.preload'
               and [(a.name, a.asname) for a in node.names] == [('ensure', None)]]
    if len(matches) != 1:
        raise ValueError('One original prefix ensure import required')
    target = matches[0]
    class Bind(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node is target:
                return ast.copy_location(ast.Assign(targets=[ast.Name(id='ensure', ctx=ast.Store())],
                    value=ast.Name(id='_prefix_ensure004', ctx=ast.Load())), node)
            return node
    tree = ast.fix_missing_locations(Bind().visit(tree))
    if job_argv is not None:
        calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)
               and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
               and node.func.value.id=='os' and node.func.attr=='execv']
        if len(calls)!=1 or len(calls[0].args)!=2:
            raise ValueError('One original bootstrap exec required')
        calls[0].args[1]=ast.Call(func=ast.Name(id='_job_argv004',ctx=ast.Load()),
            args=[ast.Name(id='base',ctx=ast.Load()),ast.Name(id='python',ctx=ast.Load())],keywords=[])
        ast.fix_missing_locations(tree)
    namespace = dict(vars(original_bootstrap), _revision_restore=restore_callback,
        _prefix_ensure004=make_ensure(original_restore, original_preload), _job_argv004=job_argv)
    exec(compile(tree, str(original_bootstrap.__file__)+'::prefix_order004', 'exec'), namespace)
    return namespace['main']
