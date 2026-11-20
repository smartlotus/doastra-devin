"""B1 CPU bootstrap-only correction; preserve scientific source and finite scope."""
import ast
import copy
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'revision003'
WORKER=HERE.parent/'revision002/worker.py'
ROOT=HERE.parents[4]
READBACK=ROOT/'reports/act_eval_resume_20261024/cpu_runtime001_evidence/INPUT_READBACK.json'
READBACK_SHA='25c853a45539fcea5dd6b7b98e09137fe64ac6b243a45f0fb1094cb596076c1c'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def layout_source():
    assert sha(READBACK)==READBACK_SHA
    proof=json.loads(READBACK.read_bytes())
    assert proof['layout']=='PROVIDER_EXPANDED_ORIGINAL_FIVE_MEMBERS' and len(proof['files'])==5
    return '''CPU_FILES='''+repr(proof['files'])+'''
cpu_candidates=[]
for changes in Path('/kaggle/input').rglob('python3.13_amd64.changes'):
 if hashlib.sha256(changes.read_bytes()).hexdigest()==CPU_FILES['python3.13_amd64.changes']['sha256']:
  cpu_candidates.append(changes.parent)
assert len(cpu_candidates)==1,'Exactly one original expanded CPU input required'
assets=cpu_candidates[0]
for name,ref in CPU_FILES.items():
 path=assets/name
 assert path.is_file() and not path.is_symlink(),'Original regular CPU input required'
 assert path.stat().st_size==ref['bytes'],'Original CPU input size differs'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['sha256'],'Original CPU input hash differs'
(root/'CPU_INPUT_LAYOUT.json').write_text(json.dumps(dict(layout='PROVIDER_EXPANDED_ORIGINAL_FIVE_MEMBERS',files=CPU_FILES),indent=2))
'''

def worker_source():
    source=WORKER.read_bytes().decode('utf-8');lines=source.splitlines(True)
    tree=ast.parse(source)
    overlays=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OVERLAY' for t in n.targets)]
    assert len(overlays)==2
    first=ast.literal_eval(overlays[0].value)
    assert set(first)-set(ast.literal_eval(overlays[1].value))=={'bridge.py','exact_runtime.py'}
    assert all(first[k]==v for k,v in ast.literal_eval(overlays[1].value).items())
    assert hashlib.sha256(first['exact_runtime.py']['text'].encode()).hexdigest()==sha(ROOT/'research/act_eval_suffix_kaggle_20261026/exact_runtime_integration.py')
    # Preserve the intended original full overlay instead of overwriting it.
    duplicate=overlays[1];lines[duplicate.lineno-1:duplicate.end_lineno]=['# Keep the original full OVERLAY, including bridge.py and exact_runtime.py.\n']
    source=''.join(lines)
    start=source.index("cpu_inputs=list(");end=source.index("(base/'CPU_RECEIPT.json')",start)
    source=source[:start]+layout_source()+'\n'+source[end:]
    return source

def notebook():
    old=json.loads((OLD/'notebook.ipynb').read_bytes());new=copy.deepcopy(old)
    source=''.join(old['cells'][0]['source']);tree=ast.parse(source)
    write=next(n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and isinstance(n.value.func,ast.Attribute) and ast.unparse(n.value.func)=='worker.write_text')
    lines=source.splitlines(True)
    lines[write.lineno-1:write.end_lineno]=["worker.parent.mkdir(parents=True,exist_ok=True)\n",'worker.write_bytes('+repr(worker_source().encode())+")\n"]
    source=''.join(lines);new['cells'][0]['source']=source.splitlines(True)
    new['cells'][0]['id']='b1-export-'+hashlib.sha256(('0\n'+source).encode()).hexdigest()[:20]
    return new

def validate():
    assert sha(OLD/'notebook.ipynb')=='d79307a3e30c748a956b09334ae9c7f48c00f9fcb0e82837206e5d9b09ff2d66'
    assert sha(WORKER)=='8bdefb94ed843decaf3d3a9f6ccc5a52d023a3d1b3d4b7b33617011c91d1c2f2'
    assert (HERE/'worker.py').read_bytes()==worker_source().encode()
    assert json.loads((HERE/'notebook.ipynb').read_bytes())==notebook()
    original=ast.parse(WORKER.read_text());new=ast.parse(worker_source())
    # Every statement from exact interpreter preparation to scientific call is identical.
    def tail(t):
        i=next(i for i,n in enumerate(t.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='exact' for x in n.targets))
        return [ast.dump(n) for n in t.body[i:]]
    assert tail(original)==tail(new)
    p=json.loads((HERE/'PREPARED.json').read_bytes());old=json.loads((OLD/'PREPARED.json').read_bytes())
    for k,v in old.items():
        if k not in ('status','notebook_sha256','worker_sha256','worker_path','predecessor_notebook_sha256'):assert p[k]==v,k
    assert p['notebook_sha256']==sha(HERE/'notebook.ipynb') and p['worker_sha256']==sha(HERE/'worker.py')
    return p

def request_values(new_ref,new_title):
    validate()
    if new_ref=='lotus30/b1-final10000-cpu-export003':raise ValueError('Preserve failed revision003 identity')
    from research.b1_remaining_kaggle_20261025.paired_evaluation001.export_cpu001.revision003.prepare import request_values as previous
    result=previous(new_ref,new_title)
    result['text']=(HERE/'notebook.ipynb').read_bytes().decode('utf-8')
    return result

if __name__=='__main__':print(json.dumps({'status':'VALIDATED_NOT_SUBMITTED','notebook_sha256':validate()['notebook_sha256']}))
