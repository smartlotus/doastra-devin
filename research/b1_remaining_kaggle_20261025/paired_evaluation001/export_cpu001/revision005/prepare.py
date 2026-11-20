"""CPU005 exact original serializer-body binding; no provider work on import."""
import ast
import copy
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'revision004'
ROOT=HERE.parents[4]
OLD_NOTEBOOK='c54078449926a57f44242518ff7d6a7318932094267ad68e457a795221fba7fc'
OLD_WORKER='a252c5f86a9a1c1c38ebee59c221b482fa5e8f6c866e596d31834948ed1d8463'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def worker_source():
    assert sha(OLD/'worker.py')==OLD_WORKER
    source=(OLD/'worker.py').read_bytes().decode();tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OVERLAY' for t in n.targets))
    overlay=ast.literal_eval(node.value);bridge=overlay['bridge.py']['text']
    assert bridge.count('output=original.serialize(')==1
    bridge=bridge.replace('output=original.serialize(','from serializer_adapter import serialize\n        output=serialize(original,',1)
    overlay['bridge.py']={'text':bridge,'sha256':hashlib.sha256(bridge.encode()).hexdigest()}
    adapter=(HERE/'serializer_adapter.py').read_bytes().decode()
    overlay['serializer_adapter.py']={'text':adapter,'sha256':hashlib.sha256(adapter.encode()).hexdigest()}
    lines=source.splitlines(True);lines[node.lineno-1:node.end_lineno]=['OVERLAY='+repr(overlay)+'\n']
    return ''.join(lines)

def notebook():
    assert sha(OLD/'notebook.ipynb')==OLD_NOTEBOOK
    new=copy.deepcopy(json.loads((OLD/'notebook.ipynb').read_bytes()))
    source=''.join(new['cells'][0]['source']);tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
              and ast.unparse(n.value.func)=='worker.write_bytes')
    lines=source.splitlines(True);lines[node.lineno-1:node.end_lineno]=['worker.write_bytes('+repr(worker_source().encode())+')\n']
    source=''.join(lines);new['cells'][0]['source']=source.splitlines(True)
    new['cells'][0]['id']='b1-export-'+hashlib.sha256(('0\n'+source).encode()).hexdigest()[:20]
    return new

def validate():
    assert (HERE/'worker.py').read_bytes()==worker_source().encode()
    assert json.loads((HERE/'notebook.ipynb').read_bytes())==notebook()
    old=json.loads((OLD/'PREPARED.json').read_bytes());p=json.loads((HERE/'PREPARED.json').read_bytes())
    for k,v in old.items():
        if k not in ('status','notebook_sha256','worker_sha256','worker_path','predecessor_notebook_sha256'):assert p[k]==v,k
    assert p['notebook_sha256']==sha(HERE/'notebook.ipynb') and p['worker_sha256']==sha(HERE/'worker.py')
    return p

def request_values(new_ref,new_title):
    validate()
    if new_ref=='lotus30/b1-final10000-cpu-export004':raise ValueError('Preserve CPU004 attempt')
    from research.b1_remaining_kaggle_20261025.paired_evaluation001.export_cpu001.revision004.prepare import request_values as previous
    values=previous(new_ref,new_title);values['text']=(HERE/'notebook.ipynb').read_bytes().decode('utf-8')
    return values

if __name__=='__main__':print(json.dumps({'status':'VALIDATED_NOT_SUBMITTED','notebook_sha256':validate()['notebook_sha256']}))
