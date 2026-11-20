"""Preserve original process functions, changing only explicit new-entry argv."""
import ast
import hashlib
from pathlib import Path
from .adapter import make_ensure

HASHES={
    'job':'7dcf3113d683e5ae65aac3bed5f8acfbdaab731998bb3f87ad0a8ad0ae0afba4',
    'cloud':'586e66cb9a02fdaf303a0c628b1cc9c2ec7137950942a382c0c0074cca66ca97',
    'worker':'be26c857b9788cd8ec9ef1b2bd5db2f6c29fef1d7b92d8f547c705344ad6a2a4'}


def tree(source, mode):
    if hashlib.sha256(source).hexdigest()!=HASHES[mode]:
        raise ValueError('Original process-chain source differs')
    name='run' if mode=='worker' else 'main'
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name]
    if len(nodes)!=1:raise ValueError('One original process function required')
    result=ast.Module(body=nodes,type_ignores=[])
    if mode in ('job','cloud'):
        target='Popen' if mode=='job' else 'dispatch'
        calls=[n for n in ast.walk(result) if isinstance(n,ast.Call)
            and ((isinstance(n.func,ast.Attribute) and n.func.attr==target)
                 or (isinstance(n.func,ast.Name) and n.func.id==target))]
        if len(calls)!=1:raise ValueError('One original child launch required')
        expected='research.act_eval_suffix_20261024.'+('cloud_job' if mode=='job' else 'run_worker')
        if not isinstance(calls[0].args[0],ast.List) or not any(isinstance(x,ast.Constant) and x.value==expected for x in calls[0].args[0].elts):
            raise ValueError('Original child argv differs')
        calls[0].args[0]=ast.Call(func=ast.Name(id='_next_argv004',ctx=ast.Load()),
            args=[ast.Name(id='base',ctx=ast.Load())],keywords=[])
    else:
        matches=[n for n in ast.walk(result) if isinstance(n,ast.ImportFrom)
            and n.module=='research.act_eval_resume_20261024.preload'
            and [(a.name,a.asname) for a in n.names]==[('ensure',None)]]
        if len(matches)!=1:raise ValueError('One worker prefix binding required')
        target=matches[0]
        class Bind(ast.NodeTransformer):
            def visit_ImportFrom(self,node):
                if node is target:
                    return ast.copy_location(ast.Assign(targets=[ast.Name(id='ensure',ctx=ast.Store())],
                        value=ast.Name(id='_prefix_ensure004',ctx=ast.Load())),node)
                return node
        result=Bind().visit(result)
    return ast.fix_missing_locations(result)


def entry(module, mode, *, next_argv=None, original_restore=None, original_preload=None):
    adapted=tree(Path(module.__file__).read_bytes(),mode)
    namespace=dict(vars(module),_next_argv004=next_argv)
    if mode=='worker':
        namespace['_prefix_ensure004']=make_ensure(original_restore,original_preload)
    exec(compile(adapted,str(module.__file__)+'::prefix_order004','exec'),namespace)
    return namespace['run' if mode=='worker' else 'main']
