"""Bind the exact original serialization body to the accepted segmented final.

The caller's original bridge validates the accepted-final receipt and full state.
No six-model completion receipt is synthesized and the original file is untouched.
"""
import ast
import copy
import hashlib
from pathlib import Path

SOURCE_SHA='b6e0c7a7b228ad2d11b09ec42aa87ed4cdb6cad2e4d5b644d72a0181db8a2435'

def bound_ast(raw):
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError('Exact original serializer required')
    tree=ast.parse(raw)
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='export')
    # Imports and registered model selection are copied, never reimplemented.
    imports=[n for n in original.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    item=next(n for n in original.body if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='item' for t in n.targets))
    start=next(i for i,n in enumerate(original.body) if isinstance(n,ast.Assign)
               and any(isinstance(t,ast.Name) and t.id=='value' for t in n.targets))
    declaration=ast.parse('def serialize(root,run,model_id,destination,outer,data,result,record,obj,receipt):\n pass').body[0]
    declaration.body=copy.deepcopy(imports+[item]+original.body[start:])
    return ast.fix_missing_locations(ast.Module(body=[declaration],type_ignores=[]))

def bind(original):
    path=Path(original.__file__)
    tree=bound_ast(path.read_bytes())
    namespace=dict(vars(original))
    exec(compile(tree,str(path)+'::accepted-final-serialization','exec'),namespace)
    return namespace['serialize']

def serialize(original,root,run,model_id,destination,outer,data,result,record,obj,receipt):
    return bind(original)(root,run,model_id,destination,outer,data,result,record,obj,receipt)
