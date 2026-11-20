"""Build an explicit private qualification packet; does not upload or launch."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from .schedule import DATA_SHA
from .backend import STATE_SHA
from .worker import SCHEDULE_SHA

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def prepare(destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    source=destination/'source';source.mkdir()
    files=['research/__init__.py','research/b1_cloud_eval_20261021/adapter.py',
        'research/kaggle_adapter_20261024/b1_execution.py','research/kaggle_adapter_20261024/environment.py',
        'research/pusht_formal_act_20261024/portable_unit/__init__.py',
        'research/pusht_formal_act_20261024/portable_unit/state.py']
    files += ['research/b1_exposure_screen_20261025/'+n for n in
              ('__init__.py','schedule.py','worker.py','backend.py','staging.py','entry.py','supervisor.py')]
    for name in files:
        ast.parse((ROOT/name).read_text(encoding='utf-8-sig'))
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    old=ROOT/'.runtime/b1_offline_compare_20261024/inputs001'
    shutil.copytree(old/'first_inference',source/'inputs/first_inference')
    shutil.copyfile(old/'environment_source.py',source/'inputs/environment_source.py')
    model=json.loads((old/'SCOPE.json').read_text())['model']
    (source/'inputs/EXPECTED_MODEL.json').write_text(json.dumps(model,indent=2),encoding='utf-8')
    schedule=ROOT/'.runtime/b1_exposure_screen_20261025/SCHEDULE.json'
    if digest(schedule)!=SCHEDULE_SHA:raise ValueError('Schedule differs')
    shutil.copyfile(schedule,source/'SCHEDULE.json')
    members={p.relative_to(source).as_posix():digest(p) for p in sorted(source.rglob('*')) if p.is_file()}
    with tarfile.open(destination/'source.bin','x') as t:
        for name in members:t.add(source/name,arcname=name,recursive=False)
    for name,path,expected in (
        ('training.bin',ROOT/'.runtime/kaggle_adapter_20261024/b1_data_readback002/data.tar',DATA_SHA),
        ('state.bin',ROOT/'.runtime/kaggle_adapter_20261024/b1_state_readback001/state.tar',STATE_SHA)):
        if digest(path)!=expected:raise ValueError('Input archive differs')
        shutil.copyfile(path,destination/name)
        if digest(destination/name)!=expected:raise ValueError('Copied input differs')
    binding={'scope':'B1_EXPOSURE_BACKEND_QUAL001','policy_construction_cap':1,'optimizer_update_cap':1,
        'anchor_prediction_cap':2,'native_calls':0,'qualification_seconds':180,'shutdown_grace_seconds':30,
        'environment_and_staging_seconds':1800,'automatic_replay':False,'source_members':members,
        'assets':{n:{'sha256':digest(destination/n),'bytes':(destination/n).stat().st_size}
                  for n in ('source.bin','training.bin','state.bin')},'schedule_sha256':SCHEDULE_SHA,
        'authority':'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'}
    (destination/'BINDING.json').write_text(json.dumps(binding,indent=2),encoding='utf-8')
    return binding
