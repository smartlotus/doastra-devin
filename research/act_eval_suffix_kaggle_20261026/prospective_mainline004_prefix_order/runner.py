"""New source-bound entry; delegates ownership/STOP/exit to original launchers."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

BOOTSTRAP_SHA = '3bb0cfcbbe9de7bf00b91e572112e7f63b13645e24bb0224b9ced5a732d13816'
OUTER_SHA = '7e02a69062451d872718e09b302c6a055ee433054529c4aea9e4a5171dc34c38'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binding(expected):
    here = Path(__file__).resolve().parent
    path = here/'REVISION.json'
    if sha(path) != expected:
        raise ValueError('New runtime revision binding differs')
    value = json.loads(path.read_bytes())
    if set(value['sources']) != {'runner.py', 'expanded_restore.py', 'adapter.py', 'read_retry.py', 'process_chain.py'}:
        raise ValueError('Explicit new entry source set required')
    for name, digest in value['sources'].items():
        if sha(here/name) != digest:
            raise ValueError('New runtime entry source differs')
    if value['archive_provenance']['sha256'] != value['training_archive_sha256']:
        raise ValueError('Original archive provenance binding differs')
    return value


def bootstrap_tree(source):
    """Original execute/main AST; inject only the existing prepare callback argument."""
    if hashlib.sha256(source).hexdigest() != BOOTSTRAP_SHA:
        raise ValueError('Original bootstrap source differs')
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('execute', 'main')]
    if len(nodes) != 2:
        raise ValueError('Original execute/main entry differs')
    calls = [n for n in ast.walk(nodes[0]) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'prepare']
    if len(calls) != 1 or calls[0].keywords or len(calls[0].args) != 4:
        raise ValueError('Original restore injection point differs')
    calls[0].keywords.append(ast.keyword(arg='restore_environment',
        value=ast.Name(id='_revision_restore', ctx=ast.Load())))
    return ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))


def adapted_bootstrap(original, restore):
    adapted = bootstrap_tree(Path(original.__file__).read_bytes())
    namespace = dict(vars(original), _revision_restore=restore)
    exec(compile(adapted, str(Path(__file__).resolve())+'::original_bootstrap_revision003', 'exec'), namespace)
    return namespace['main']


def main(mode, base, expected):
    base = Path(base).resolve(); value = binding(expected)
    # Each original child retains PYTHONPATH=cold; explicitly expose only this bound overlay.
    overlay=Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(overlay))
    import research
    package=str(overlay/'research')
    if package not in research.__path__:research.__path__.append(package)
    # Child environment remains original PYTHONPATH=cold; no global path/site hook changes.
    def argv(mode, root, python=sys.executable):
        return [str(python), '-B', '-s', '-P', str(Path(__file__).resolve()), mode, '--base', str(root), '--binding-sha', expected]
    if mode in ('job', 'cloud', 'worker'):
        from research.act_eval_suffix_kaggle_20261026.prospective_mainline004_prefix_order.process_chain import entry
        names={'job':'job_launcher','cloud':'cloud_job','worker':'run_worker'}
        original=importlib.import_module('research.act_eval_suffix_20261024.'+names[mode])
        if mode=='worker':
            restore=importlib.import_module('research.act_eval_resume_20261024.restore')
            preload=importlib.import_module('research.act_eval_resume_20261024.preload')
            return entry(original, mode, original_restore=restore, original_preload=preload)(base, json.loads((base/'CONFIG_DEPLOYED.json').read_bytes()))
        return entry(original, mode, next_argv=lambda root:argv('cloud' if mode=='job' else 'worker',root))(base)
    if mode == 'outer':
        from research.act_eval_suffix_20261024 import outer_launcher
        if sha(outer_launcher.__file__) != OUTER_SHA:
            raise ValueError('Original outer launcher differs')
        return outer_launcher.run(base, argv=[sys.executable, '-B', '-s', '-P',
            str(Path(__file__).resolve()), 'bootstrap', '--base', str(base), '--binding-sha', expected])
    from research.act_eval_suffix_20261024 import bootstrap
    from research.pusht_formal_eval_20261024 import restore_environment
    spec = importlib.util.spec_from_file_location('act_expanded_restore003', Path(__file__).with_name('expanded_restore.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    restore = module.make_restore(value['training_mount'], restore_environment, value['archive_provenance'])
    # Original main retains BOOTSTRAP_ERROR and original execute retains model restores,
    # resume-prefix verification, deployment binding and final job-launcher exec.
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline004_prefix_order.adapter import bootstrap_main
    original_restore = importlib.import_module('research.act_eval_resume_20261024.restore')
    original_preload = importlib.import_module('research.act_eval_resume_20261024.preload')
    return bootstrap_main(bootstrap, restore, original_restore, original_preload, bootstrap_tree, job_argv=lambda root,python:argv('job',root,python))(base, base/'BOOTSTRAP_PLAN.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['outer', 'bootstrap', 'job', 'cloud', 'worker'])
    p.add_argument('--base', required=True); p.add_argument('--binding-sha', required=True)
    a = p.parse_args()
    result=main(a.mode, a.base, a.binding_sha)
    raise SystemExit(result if type(result) is int else 0)
