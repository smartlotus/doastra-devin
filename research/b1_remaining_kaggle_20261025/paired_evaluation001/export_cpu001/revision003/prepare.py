"""Metadata-only successor; no provider calls and no notebook execution."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'revision002'
ROOT=HERE.parents[4]
OLD_SHA='ad2456ee7b8774b829a53ab9b88283399859506b2c2fc3046ba6c394f4671f28'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def revised(original):
    value=copy.deepcopy(original)
    value['metadata']['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
    value['metadata']['language_info']={'name':'python','file_extension':'.py','mimetype':'text/x-python',
        'pygments_lexer':'ipython3','codemirror_mode':{'name':'ipython','version':3},'nbconvert_exporter':'python'}
    for i,cell in enumerate(value['cells']):
        cell['id']='b1-export-'+hashlib.sha256((str(i)+'\n'+''.join(cell['source'])).encode()).hexdigest()[:20]
    return value

def validate():
    assert sha(OLD/'notebook.ipynb')==OLD_SHA
    old=json.loads((OLD/'notebook.ipynb').read_bytes())
    new=json.loads((HERE/'notebook.ipynb').read_bytes())
    assert new==revised(old),'Only the explicit metadata/cell-id revision is allowed'
    for before,after in zip(old['cells'],new['cells']):
        assert before['source']==after['source']
        if before['cell_type']=='code':
            assert ast.dump(ast.parse(''.join(before['source'])))==ast.dump(ast.parse(''.join(after['source'])))
    p=json.loads((HERE/'PREPARED.json').read_bytes())
    original=json.loads((OLD/'PREPARED.json').read_bytes())
    assert p['notebook_sha256']==sha(HERE/'notebook.ipynb')
    assert sha(OLD/'worker.py')==original['worker_sha256']
    for key,value in original.items():
        if key not in ('notebook_sha256','status'):assert p[key]==value,key
    return p

def request_values(new_ref,new_title):
    """Root consumes this with the existing single-save transport, under a new identity."""
    validate()
    if not re.fullmatch(r'lotus30/[a-z0-9-]+',new_ref) or new_ref in (
        'lotus30/b1-final886102-cpu-export001','lotus30/b1-final10000-cpu-inference-export001'):
        raise ValueError('Root-selected new kernel identity required')
    if not new_title or new_title=='B1 Final10000 CPU Inference Export001':
        raise ValueError('New title required because provider may derive its slug')
    from research.b1_remaining_kaggle_20261025.paired_evaluation001.cpu_dispatch001.dispatch import request_values as original
    result=original()
    result.update(slug=new_ref,new_title=new_title,text=(HERE/'notebook.ipynb').read_bytes().decode('utf-8'))
    return result

if __name__=='__main__':print(json.dumps({'status':'VALIDATED_OFFLINE','notebook_sha256':validate()['notebook_sha256']}))
