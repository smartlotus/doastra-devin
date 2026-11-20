"""Separate per-final CPU export preparation; no provider or model calls."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import re
from ..revision005 import prepare as old
from research.b1_remaining_kaggle_20261025.archive_retention import binding

HERE=Path(__file__).resolve().parent
ROOT=old.ROOT
CAMPAIGN=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
MODELS={21:dict(id='dose120_seed886102',dose=120,seed=886102),
        32:dict(id='dose30_seed886103',dose=30,seed=886103),
        43:dict(id='dose120_seed886103',dose=120,seed=886103)}
OLD_WORKER='e3ffa843a4b7fabacf87d13f573a53b736ad9686cb39df44f2dbd0afb39341a6'
OLD_NOTEBOOK='2b1a453687d8a254ba23df073f4dd5263a68e139ac4596f3bca59046ce80fbdf'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2);f.write('\n')
def assignment(tree,name):
    nodes=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id==name for x in n.targets)]
    if len(nodes)!=1:raise ValueError('One exact '+name+' binding required')
    return nodes[0]

def bridge_source(source,index):
    """Change only frozen model/index/path constants, not validation or science."""
    if index not in MODELS:raise ValueError('Only remaining final indices21/32/43')
    replacements={"ITEM=dict(id='dose30_seed886102',dose=30,seed=886102)":'ITEM='+repr(MODELS[index]),
        "binding.get('index')!=10":f"binding.get('index')!={index}",
        "'dose30_seed886102/step10000'":repr(MODELS[index]['id']+'/step10000'),
        "paired_evaluation001/dose30_seed886102'":"paired_evaluation001/"+MODELS[index]['id']+"'",
        "binding(10,require_archive=True)":f"binding({index},require_archive=True)",
        "unit010/export/B1_PREDECESSOR_ACCEPTANCE.json":f"unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json"}
    for before,after in replacements.items():
        expected=1
        if source.count(before)!=expected:raise ValueError('Original bridge binding changed: '+before)
        source=source.replace(before,after)
    compile(source,'bridge006.py','exec');return source

def final_inputs(index):
    if index not in MODELS:raise ValueError('Only remaining final indices21/32/43')
    # Original API proves committed controller/source/release before reading states.
    b=binding(index,require_archive=True)
    receipt=CAMPAIGN/f'unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json'
    state=receipt.with_name('state.pt');r=read(receipt)
    if (b['unit_id']!=MODELS[index]['id']+'/step10000' or r['unit']['model']!=MODELS[index]
        or r['unit']['end_step']!=10000 or r['cumulative_model_step']!=10000
        or sha(receipt)!=b['source_acceptance_sha256']
        or state.stat().st_size!=r['capsule_bytes'] or sha(state)!=r['capsule_sha256']):
        raise ValueError('Actual committed final/full state identity differs')
    return b,receipt,state

def generated(index,b):
    old.validate()
    if sha(old.HERE/'worker.py')!=OLD_WORKER or sha(old.HERE/'notebook.ipynb')!=OLD_NOTEBOOK:raise ValueError('Exact reviewed005 required')
    source=(old.HERE/'worker.py').read_bytes().decode();tree=ast.parse(source)
    overlay_node=assignment(tree,'OVERLAY');overlay=ast.literal_eval(overlay_node.value)
    bridge=bridge_source(overlay['bridge.py']['text'],index)
    overlay['bridge.py']=dict(text=bridge,sha256=hashlib.sha256(bridge.encode()).hexdigest())
    final_node=assignment(tree,'FINAL_BINDING');lines=source.splitlines(True)
    for node,text in sorted([(overlay_node,'OVERLAY='+repr(overlay)+'\n'),(final_node,'FINAL_BINDING='+repr(b)+'\n')],key=lambda row:row[0].lineno,reverse=True):
        lines[node.lineno-1:node.end_lineno]=[text]
    worker=''.join(lines);compile(worker,'worker006.py','exec')
    notebook=copy.deepcopy(read(old.HERE/'notebook.ipynb'));code=''.join(notebook['cells'][0]['source']);tree=ast.parse(code)
    node=next(n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='worker.write_bytes')
    lines=code.splitlines(True);lines[node.lineno-1:node.end_lineno]=['worker.write_bytes('+repr(worker.encode())+')\n']
    code=''.join(lines);notebook['cells'][0]['source']=code.splitlines(True)
    notebook['cells'][0]['id']='b1-export006-'+hashlib.sha256(code.encode()).hexdigest()[:16]
    return worker,notebook

def prepare(index,output,input_ref):
    output=Path(output).resolve();output.relative_to(HERE.resolve())
    if not re.fullmatch(r'lotus30/[a-z0-9-]{6,50}',input_ref) or input_ref=='lotus30/b1-final886102-cpu-export001':raise ValueError('Fresh private input identity required')
    b,receipt,state=final_inputs(index)
    worker,notebook=generated(index,b)
    output.mkdir(exist_ok=False)
    with (output/'worker.py').open('xb') as f:f.write(worker.encode())
    write(output/'notebook.ipynb',notebook)
    value=dict(schema='b1.remaining-final-cpu006.v1',status='PREPARED_ROOT_ONLY_AFTER_CPU005_PASS',index=index,model=MODELS[index],
        binding=b,source_sha256=sha(__file__),notebook_sha256=sha(output/'notebook.ipynb'),worker_sha256=sha(output/'worker.py'),
        input_ref=input_ref,input_files={'state.pt':dict(path=str(state),sha256=sha(state),bytes=state.stat().st_size),
        'B1_PREDECESSOR_ACCEPTANCE.json':dict(path=str(receipt),sha256=sha(receipt),bytes=receipt.stat().st_size)},
        private=True,gpu=False,tpu=False,internet=False,wall_seconds=1200,model_constructions=1,forward_calls=1,forward_anchors=2,
        optimizer_updates=0,native_calls=0,automatic_replay=False,requires_successful_cpu005=True)
    write(output/'PREPARED.json',value);return value

def validate(output):
    output=Path(output);v=read(output/'PREPARED.json')
    if v['source_sha256']!=sha(__file__):raise ValueError('New revision preparation source changed')
    b,receipt,state=final_inputs(v['index'])
    if b!=v['binding'] or v['model']!=MODELS[v['index']]:raise ValueError('Accepted final binding changed')
    worker,notebook=generated(v['index'],b)
    if ((output/'worker.py').read_bytes()!=worker.encode() or read(output/'notebook.ipynb')!=notebook
        or sha(output/'worker.py')!=v['worker_sha256'] or sha(output/'notebook.ipynb')!=v['notebook_sha256']):raise ValueError('Generated006 sources changed')
    if set(v['input_files'])!={'state.pt','B1_PREDECESSOR_ACCEPTANCE.json'}:raise ValueError('Exact two final input files required')
    for name,row in v['input_files'].items():
        p=state if name=='state.pt' else receipt
        if row!=dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size):raise ValueError('Input differs')
    return v

def cpu005_success(collection):
    """Require original full output collection + real successful005 receipts."""
    collection=Path(collection);v=read(collection)
    if (v.get('status')!='COMPLETE' or v.get('notebook_sha256')!=OLD_NOTEBOOK
        or v.get('exact_code_identity_before_after') is not True or v['identity']['version']!=1
        or v['identity'].get('ref')!='lotus30/b1-final10000-cpu-export005'
        or type(v['identity']['kernel_id']) is not int):raise ValueError('Actual exact CPU005 output collection required')
    root=collection.parent/'files';names=['b1_export_cpu001/SUPERVISOR.json','b1_export_cpu001/export/BRIDGE_RECEIPT.json',
        'b1_export_cpu001/export/inference/manifest.json','b1_export_cpu001/export/inference.tar.gz']
    for name in names:
        row=v['files'][name];p=root/name
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('CPU005 collected bytes differ')
    supervisor=read(root/names[0]);bridge=read(root/names[1]);manifest=read(root/names[2])
    if (supervisor.get('returncode')!=0 or supervisor.get('timed_out') is not False
        or supervisor.get('wall_cap_s')!=1200 or bridge.get('status')!='ORIGINAL_SERIALIZER_CPU_EXPORT_AND_FULL_PACK_READBACK_PASS'
        or bridge['source_binding']['index']!=10 or bridge['original_serializer_sha256']!='b6e0c7a7b228ad2d11b09ec42aa87ed4cdb6cad2e4d5b644d72a0181db8a2435'
        or bridge['counts']!={'torch_load_calls':1,'model_constructions':1,'forward_calls':1,'forward_anchors':2,'native_calls':0,'provider_calls':0,'gpu_calls':0}
        or manifest['registered_model']!=dict(id='dose30_seed886102',dose=30,seed=886102)):
        raise ValueError('Real CPU005 successful export required')
    # Check every archived member against the actual output manifest, no model load.
    import tarfile
    assets={r['relative_path']:r for r in manifest['assets']}
    with tarfile.open(root/names[3],'r:gz') as archive:
        if len(archive.getmembers())!=len(assets)+1 or set(archive.getnames())!=set(assets)|{'manifest.json'}:raise ValueError('CPU005 archive membership differs')
        for member in archive:
            if not member.isfile():raise ValueError('Only regular inference assets')
            raw=archive.extractfile(member).read();row=assets.get(member.name,{'sha256':sha(root/names[2]),'size_bytes':(root/names[2]).stat().st_size})
            if len(raw)!=row['size_bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('CPU005 inference archive changed')
    return dict(collection_sha256=sha(collection),identity=v['identity'])

def request_values(output,new_ref,new_title,input_readback,cpu005_collection):
    cpu005_success(cpu005_collection)
    v=validate(output);r=read(input_readback)
    expected={n:{k:row[k] for k in ('bytes','sha256')} for n,row in v['input_files'].items()}
    if (r.get('status')!='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED' or r.get('private') is not True
        or r['dataset_ref']!=v['input_ref']+'/1' or any(r['files'].get(n)!=row for n,row in expected.items())):
        raise ValueError('New exact private final-state input readback required')
    values=old.request_values(new_ref,new_title)
    if new_ref=='lotus30/b1-final10000-cpu-export005':raise ValueError('Preserve CPU005 identity')
    values['text']=(Path(output)/'notebook.ipynb').read_bytes().decode()
    values['dataset_data_sources']=values['dataset_data_sources'][:-1]+[v['input_ref']+'/1']
    return values

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True,choices=MODELS);p.add_argument('--output',required=True);p.add_argument('--input-ref',required=True)
    a=p.parse_args();v=prepare(a.index,a.output,a.input_ref);print(json.dumps(dict(status=v['status'],index=v['index'],notebook_sha256=v['notebook_sha256'])))
