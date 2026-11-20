"""Seal the actual inference inputs and small source closure, without cloud calls."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from research.b1_cloud_eval_20261021.adapter import read,sha,verify_package
from .offline import inputs
from .worker import SCOPE_SHA

ROOT=Path(__file__).resolve().parents[2]
SOURCES=[f'research/b1_offline_compare_20261024/{name}.py' for name in ('worker','offline','compare')]+[
    'research/b1_cloud_eval_20261021/adapter.py',
    'research/pusht_formal_act_20261024/portable_unit/manifest.py']


def stage(destination):
    destination=Path(destination).resolve();destination.relative_to(ROOT)
    original=ROOT/'.runtime/b1_offline_compare_20261024/inputs001'
    if sha(original/'SCOPE.json')!=SCOPE_SHA:raise ValueError('Frozen scope differs')
    scope=read(original/'SCOPE.json')
    verify_package(original/'first_inference',scope['model'],original/'environment_source.py')
    inputs(original/'teacher',original/'teacher/OFFLINE_TEACHER_PREFIX_CONTRACT.json')
    from .compare import rows
    if sha(original/'baseline30/RESULT.json')!=scope['baseline_result_sha256']:
        raise ValueError('Saved baseline differs')
    rows(original/'baseline30','dose30_seed886101',scope)
    destination.mkdir(parents=True,exist_ok=False);package=destination/'package';package.mkdir()
    members={}
    selected=[(ROOT/name,Path(name)) for name in SOURCES]
    for name in ('SCOPE.json','environment_source.py'):
        selected.append((original/name,Path('inputs')/name))
    # Model assets are selected by the independently verified producer manifest.
    model=original/'first_inference'
    names=['manifest.json']+[a['relative_path'] for a in read(model/'manifest.json')['assets']]
    selected.extend((model/name,Path('inputs/first_inference')/name) for name in names)
    teacher=original/'teacher';contract=read(teacher/'OFFLINE_TEACHER_PREFIX_CONTRACT.json')
    names=['OFFLINE_TEACHER_PREFIX_CONTRACT.json']+[r['path'] for r in contract['source_files'].values()]
    selected.extend((teacher/name,Path('inputs/teacher')/name) for name in names)
    selected.extend((original/'baseline30'/name,Path('inputs/baseline30')/name)
                    for name in ['RESULT.json']+[f'FRAME_{i:02d}_RESULT.json' for i in range(16)])
    for source,relative in selected:
        source=source.resolve();source.relative_to(ROOT)
        target=(package/relative).resolve();target.relative_to(package)
        key=relative.as_posix()
        if key in members:raise ValueError('Duplicate package member')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        if sha(source)!=sha(target):raise ValueError('Input changed during staging')
        members[key]=dict(bytes=target.stat().st_size,sha256=sha(target))
    code='''
import sys,pathlib
sys.path.insert(0,sys.argv[1])
from research.b1_offline_compare_20261024 import worker,offline,compare
from research.b1_cloud_eval_20261021.adapter import read,verify_package,sha
r=pathlib.Path(sys.argv[1])/'inputs';s=read(r/'SCOPE.json')
assert sha(r/'SCOPE.json')==worker.SCOPE_SHA
verify_package(r/'first_inference',s['model'],r/'environment_source.py')
offline.inputs(r/'teacher',r/'teacher/OFFLINE_TEACHER_PREFIX_CONTRACT.json')
compare.rows(r/'baseline30','dose30_seed886101',s)
assert 'torch' not in sys.modules
print('ACTUAL_INPUTS_ISOLATED_IMPORT_PASS_ZERO_MODEL_CALLS')
'''
    check=subprocess.run([sys.executable,'-I','-B','-c',code,str(package)],cwd=package,
                         capture_output=True,text=True)
    if check.returncode:raise RuntimeError(check.stderr[-2000:])
    archive=destination/'OFFLINE_DIAGNOSTIC.tar'
    with tarfile.open(archive,'x') as tf:
        for name,row in sorted(members.items()):
            source=package/name
            if sha(source)!=row['sha256']:raise ValueError('Member changed before sealing')
            tf.add(source,arcname=name,recursive=False)
    result=dict(status='ACTUAL_INPUT_PACKET_VERIFIED_NOT_CUDA_EXECUTED',scope_sha256=SCOPE_SHA,
        members=members,archive=dict(bytes=archive.stat().st_size,sha256=sha(archive)),
        verification=check.stdout.strip(),model_calls=0,cloud_calls=0)
    (destination/'PREPARED.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


if __name__=='__main__':
    result=stage(sys.argv[1])
    print(json.dumps(dict(status=result['status'],archive=result['archive'],members=len(result['members']))))
