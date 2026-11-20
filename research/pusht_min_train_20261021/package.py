"""Frozen real inputs and existing ACT code; no installation or model calls."""
from pathlib import Path
import json
import tarfile
import shutil
from .driver import sha,digest,save_json


ROOT=Path(__file__).resolve().parents[2]


def build(output):
    output=Path(output).resolve();output.relative_to((ROOT/'.runtime').resolve())
    if output.exists():raise FileExistsError('Fresh immutable minimum-loop package required')
    output.mkdir(parents=True)
    data=ROOT/'.runtime/mainline_input_ready_20261021/real_inputs001'
    for source in [data/'manifest.json',*sorted((data/'episodes/2036103000').glob('*.npy'))]:
        target=output/'data'/source.relative_to(data);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    assetroot=ROOT/'.runtime/pusht_round2_20261020_v1/training_source/model_assets'
    for name in ('config.json','resnet18-f37072fd.pth'):
        target=output/'model_assets'/name;target.parent.mkdir(exist_ok=True);shutil.copyfile(assetroot/name,target)
    for directory in ('research/pusht_min_train_20261021','research/pusht_act_pool_20261021/portable_unit'):
        for source in (ROOT/directory).glob('*.py'):
            target=output/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    assets=[dict(path=p.relative_to(output).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(output.rglob('*')) if p.is_file()]
    case=dict(scope='ENGINEERING_MICROBATCH4_ACCUM4_NOT_FORMAL_24_96',
        policy_mode='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS',
        authority='R0 direct human 01a15ede-c5a0-7551-ac81-dd5beeb4baa3 and01a15edf-8748-7bd3-bcbb-ec34f313eb46 verified in source chat',
        root=2036103000,anchors=[0,7,14,21,28,35,42,49,56,63,70,77,84,91,98,112],
        batch_size=4,accumulation=4,effective_batch=16,seed=7101,
        reference_optimizer_updates=3,replay_optimizer_updates=1,total_optimizer_updates=4,
        total_training_forward=16,cut_after_step=2,replay_step=3,
        precision='fp32',AMP=False,comparison='EXACT_SAME_VM;elapsed_excluded',assets=assets,
        formal_updates=0,formal_24_96_admission=False,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
    case['case_id']=digest(case);save_json(output/'CASE.json',case)
    archive=output.with_suffix('.tar')
    with tarfile.open(archive,'x') as tf:
        for p in sorted(output.rglob('*')):
            if p.is_file():tf.add(p,arcname=p.relative_to(output).as_posix(),recursive=False)
    return dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),case_id=case['case_id'])
