"""Stage current scientific sources and exact WorldA assets; keep missing inputs UNBOUND."""
import argparse
import json
import shutil
import tarfile
from pathlib import Path
from .formal_contract import read,file_sha,validate,REQUIRED
from .formal_ledger import durable_new


def build(root,output):
    root=Path(root).resolve();output=Path(output).resolve()
    output.relative_to(root/'reports/act_time_20261021');output.mkdir(parents=True,exist_ok=False)
    src=root/'.runtime/pusht_pool_a160_20261021_v1/saved_timing_revision003.tar'
    if file_sha(src)!='9ec7766691b9ed586bc717f8a9e7332450b8e49ecccdc62fd9e26bfdabcbdd8b':
        raise ValueError('Actual qualified WorldA archive differs')
    native=output/'native';native.mkdir()
    with tarfile.open(src) as tf:
        qualification_source=output/'qualification_source';qualification_source.mkdir()
        for m in tf.getmembers():
            if not m.isfile():raise ValueError('Unexpected source archive member')
            target=(qualification_source/m.name).resolve();target.relative_to(qualification_source)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:shutil.copyfileobj(tf.extractfile(m),f)
            if not m.name.startswith('fixture_package/') and m.name.endswith('.py'):
                shared=(output/m.name).resolve();shared.relative_to(output)
                shared.parent.mkdir(parents=True,exist_ok=True)
                with shared.open('xb') as f:shutil.copyfileobj(tf.extractfile(m),f)
        selected=[m for m in tf.getmembers() if m.isfile() and
                  (m.name.startswith('fixture_package/scene/') or m.name=='fixture_package/pusht_r2/world.py')]
        for m in selected:
            rel=Path(m.name).relative_to('fixture_package');target=(native/rel).resolve();target.relative_to(native)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:shutil.copyfileobj(tf.extractfile(m),f)
    scenes=list((native/'scene').glob('*.xml'))
    # The actual producer contract, rather than directory order, names the scene.
    original=read(root/'plans/pusht_data_extension_20261022/EXECUTION_CONTRACT.json')['native_config']
    scene=original['scene']
    if scene.startswith('/'):scene='scene/'+Path(scene).name
    if not (native/scene).is_file():raise ValueError('Pinned scene path unavailable: '+scene)
    native_manifest=dict(entry='pusht_r2/world.py',scene=scene,mujoco_version='3.3.7',
                         files={p.relative_to(native).as_posix():file_sha(p) for p in native.rglob('*') if p.is_file()})
    durable_new(native/'MANIFEST.json',native_manifest)
    paths=list((root/'research/act_time_20261021').glob('formal_*.py'))+[root/'research/act_time_20261021/serving.py']
    paths += list((root/'research/pusht_act_pool_20261021/portable_unit').glob('*.py'))
    paths += [root/'reports/dispatch_admission_20261022/ACT_ROOT_RESERVATION_RECEIPT_001.json',
              root/'plans/act_time_20261021/FORMAL36_SCOPE_DECISION_001.json',
              root/'plans/act_time_20261021/FORMAL36_QUALIFICATION_DECISION_001.json',
              root/'research/pusht_observation_m2_20261021/gate.py']
    for p in paths:
        target=output/p.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    c=read(root/'plans/act_time_20261021/FORMAL36_PROPOSAL_001.json')
    for name in REQUIRED:c['bindings'].setdefault(name,dict(status='UNBOUND'))
    c['bindings'].pop('native_qualification',None)
    c['native_qualification']='PENDING_IN_SCOPE_PREFIX_BEFORE_ANY_FORMAL_OPEN'
    qualifier='plans/act_time_20261021/FORMAL36_QUALIFICATION_DECISION_001.json'
    c['bindings']['qualification_plan']=dict(status='BOUND',path=qualifier,sha256=file_sha(output/qualifier))
    c['bindings']['native_package']=dict(status='BOUND',path='native/MANIFEST.json',sha256=file_sha(native/'MANIFEST.json'))
    decision='plans/act_time_20261021/FORMAL36_SCOPE_DECISION_001.json'
    c['bindings']['scope_decision']=dict(status='BOUND',path=decision,sha256=file_sha(output/decision))
    c['source_sha256']={p.relative_to(output).as_posix():file_sha(p) for p in output.rglob('*.py')}
    c['native_calls_per_unit_caps']=dict(model_constructors=1,data_constructors=2,scientific_reset=1,
        forward_calls=1,renderer_constructors=1,renders=2002,live_controls=1000,live_physics=50000)
    c['native_calls_all36_caps']={k:36*v for k,v in c['native_calls_per_unit_caps'].items()}
    c['query_caps']=dict(ACT_H6=2004,ACT_H1=12000,ACT_TE=12000,total=26004)
    missing=validate(c,output,require_bound=False);durable_new(output/'CONTRACT.json',c)
    archive=output.with_suffix('.tar')
    with tarfile.open(archive,'x') as tf:
        for p in sorted(output.rglob('*')):
            if p.is_file():tf.add(p,arcname=p.relative_to(output).as_posix(),recursive=False)
    relocated=output.with_name(output.name+'_relocated');relocated.mkdir()
    with tarfile.open(archive) as tf:tf.extractall(relocated,filter='data')
    actual=read(relocated/'CONTRACT.json');assert validate(actual,relocated,require_bound=False)==missing
    # Production preflight must stop before importing Torch/model/native runtime.
    from .formal_evaluate import preflight
    try:preflight(relocated/'CONTRACT.json',relocated)
    except ValueError as exc:
        if not str(exc).startswith('UNBOUND:'):raise
    else:raise AssertionError('Unbound package became launchable')
    return dict(status='RELOCATED_REAL_READER_UNBOUND_REFUSAL_PASS',archive=str(archive),
                sha256=file_sha(archive),bytes=archive.stat().st_size,missing=missing,
                model_loads=0,native_calls=0,network=0,launch_ready=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);p.add_argument('--receipt',required=True)
    a=p.parse_args();result=build(a.root,a.output);durable_new(a.receipt,result);print(json.dumps(result))
