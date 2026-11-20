"""Prepare bounded source/input closure and notebook locally; no publication."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2)
def row(p):return {'bytes':Path(p).stat().st_size,'sha256':sha(p)}


def notebook(bundle,config,config_sha,output):
    source_hash=sha(HERE/'SOURCE_SHA256.json')
    code=f'''# Values are public mount paths and hashes only, never credentials.
BUNDLE={bundle!r}
CONFIG={config!r}
CONFIG_SHA256={config_sha!r}
from pathlib import Path
import hashlib,subprocess,sys,os,signal
if not all((BUNDLE,CONFIG,CONFIG_SHA256)):
    raise RuntimeError('Root must bind actual published source/config inputs')
bundle=Path(BUNDLE).resolve(); config=Path(CONFIG).resolve()
if not bundle.is_relative_to('/kaggle/input') or not config.is_relative_to('/kaggle/input'):
    raise RuntimeError('Read-only actual mounts required')
if hashlib.sha256((bundle/'SOURCE_SHA256.json').read_bytes()).hexdigest()!={source_hash!r}:
    raise RuntimeError('Bound source differs')
child=subprocess.Popen([sys.executable,'-B',str(bundle/'launch.py'),'--config',str(config),'--sha256',CONFIG_SHA256],start_new_session=True)
try:
    rc=child.wait(timeout=2385)  # reserve15 seconds for owned-child teardown
except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGTERM)
    try: child.wait(timeout=10)
    except subprocess.TimeoutExpired: os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
    raise RuntimeError('Original outer wall bound reached; no replay')
if rc: raise RuntimeError('Hold008 failed; retain output; no automatic retry')
print('Local worker commit only; root must collect, audit and confirm provider release')
'''
    ast.parse(code)
    write(output,{'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'accelerator':'none'},
        'cells':[{'cell_type':'markdown','metadata':{},'source':['# B2 hold008 CPU teacher contrast\n','Native execution is NOT performed by local generation. Root must supply actual admission and inputs. Internet off; CPU only.']},
        {'cell_type':'code','metadata':{},'source':code.splitlines(True),'execution_count':None,'outputs':[]}]})


def package():
    freeze_path=ROOT/'research/b2_kaggle_20261026/hold006/FREEZE.json'
    frozen=read(freeze_path)
    sources={}
    for rel,digest in frozen['files'].items():
        path=ROOT/rel
        if sha(path)!=digest:raise ValueError('Frozen input changed:'+rel)
        sources[rel]=row(path)
    sources[freeze_path.relative_to(ROOT).as_posix()]=row(freeze_path)
    packet=HERE/'hold006_source_inputs.tar'
    with tarfile.open(packet,'x') as t:
        for rel in sorted(sources):t.add(ROOT/rel,arcname=rel,recursive=False)
    can=read(ROOT/'research/can_kaggle_20261026/runtime011_cloud/ASSETS.json')
    original=read(ROOT/'reports/branch1_fresh_batch04_20261023/runtime/INPUT_OBJECTS.json')
    versions=read(ROOT/'reports/colab_maintenance_20261021/storage/b1_native_metadata_small_text/manifest.json')['versions']
    versions['psutil']='7.2.2'
    asset={'revision':'B2_HOLD008_CPU_LAUNCH','python_dataset_ref':can['python_dataset_ref'],
        'python_files':can['python_files'],'plan_sha256':sha(ROOT/'reports/b2_kaggle_20261026/hold005/PLAN.json'),
        'freeze_sha256':sha(freeze_path),'source_packet':{**row(packet),'local_path':packet.relative_to(ROOT).as_posix(),'kaggle_ref':None},
        'source_files':sources,'native_environment':{**original['native_environment'],'local_path':None,'kaggle_ref':None},
        'psutil_supplement':{**original['psutil_supplement'],'local_path':None,'kaggle_ref':None},
        'environment_manifest_sha256':original['environment_manifest_sha256'],
        'versions':versions,'libraries':can['libraries'],
        'library_local_map':read(ROOT/'.runtime/can_kaggle_20261026/runtime009/LIBRARY_MAP.json'),
        'library_publication':'PENDING_ROOT_PUBLICATION_OR_MATCHING_INPUT; not implied by Can011 preparation',
        'bootstrap_reuse':{'path':'research/can_kaggle_20261026/runtime011_cloud/exact_runtime.py','sha256':sha(HERE/'exact_runtime.py')},
        'process_function_reuse':{'path':'research/can_kaggle_20261026/runtime011_cloud/worker.py','sha256':sha(ROOT/'research/can_kaggle_20261026/runtime011_cloud/worker.py'),'function':'run; exact AST source extraction'},
        'source_status':'LOCAL_GENERATED_NOT_PUBLISHED','only_confirmed_kaggle_input':can['python_dataset_ref']}
    write(HERE/'ASSETS.json',asset)
    config={'owner':'01a1697a-601b-7c50-bc59-0cda4d940adf','cpu_only':True,'output':'/kaggle/working/b2_hold008_once',
        'python_root':None,'native_environment':None,'psutil_supplement':None,'source_packet':None,
        'provider':{'kernel_id':None,'version':None,'ref':None},
        'libraries':{k:None for k in asset['libraries']},
        'receipts':{k:{'path':None,'sha256':None,'bytes':None} for k in ('provider','resource','storage','short_grant')}}
    write(HERE/'CONFIG.template.json',config)
    files={p.name:row(p) for p in sorted(HERE.glob('*.py'))}
    files.update({name:row(HERE/name) for name in ('ASSETS.json','CONFIG.template.json')})
    write(HERE/'SOURCE_SHA256.json',{'files':files})
    notebook(None,None,None,HERE/'b2_hold008_cpu.ipynb')
    print(json.dumps({'packet':row(packet),'files':len(sources),'indexed_inputs':1,'native_calls':0}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',action='store_true');p.add_argument('--bundle');p.add_argument('--config');p.add_argument('--config-sha256');p.add_argument('--notebook');a=p.parse_args()
    if a.package:package()
    else:
        if not all((a.bundle,a.config,a.config_sha256,a.notebook)):p.error('Exact public bundle/config mount, config hash and new notebook path required')
        notebook(a.bundle,a.config,a.config_sha256,a.notebook)
