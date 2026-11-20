"""Build a relocatable MX engineering capsule using the existing qualified root."""
from pathlib import Path
import json
import shutil
import tarfile
from research.pusht_act_pool_20261021.portable_unit.manifest import sha,digest,atomic

ROOT=Path(__file__).resolve().parents[2]


def build(output):
    output=Path(output).resolve();output.relative_to((ROOT/'reports/act_time_mix_20261021/local').resolve())
    output.mkdir(parents=True,exist_ok=False)
    source=ROOT/'.runtime/pusht_min_train_20261021/bundle_final'
    for directory in ('data','model_assets'):
        shutil.copytree(source/directory,output/directory)
    for directory in ('research/act_time_mix_20261021','research/pusht_act_pool_20261021/portable_unit'):
        for p in (ROOT/directory).glob('*.py'):
            dest=output/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    assets=[dict(path=p.relative_to(output).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
        for p in sorted(output.rglob('*')) if p.is_file()]
    c=dict(scope='MX01_ENGINEERING_TWO_ARMS_3_PLUS_1_NOT_FORMAL',proposal='ACT_ADJACENT_TIME_MIX_V1',
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; R0 delegated MX01 independent preparation and minimal loop 20261021',
        policy='PARALLEL_MIN_NO_ARTIFICIAL_TIME_OR_CU_CAP',user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',
        initialization='INDEPENDENT_ENGINEERING_NATIVE_ACT_SEED7101_STEP0_NOT_96_FINAL',seed=7101,
        anchors=[1,56,111,112],root=2036103000,arms={'C0':0.,'C1':.1},batch=4,accumulation=1,
        per_arm_reference_optimizer_updates=3,per_arm_replay_optimizer_updates=1,total_optimizer_updates=8,
        current_forward=8,anchor_forward=8,backward=8,cut_step=2,replay_step=3,
        gradient_clip=10,AdamW=dict(lr=1e-5,betas=[.9,.999],weight_decay=1e-4),cosine=dict(steps=250,end_lr=1e-6),
        comparison='EXACT_SAME_VM_FULL_STATE_STEP3_NO_TOLERANCE_RELAXATION',formal_updates=0,native_rollouts=0,
        statistics_scope='ONE_REAL_ROOT_DIAGNOSTIC_ONLY_NOT_BASE24',assets=assets)
    c['case_id']=digest(c);atomic(output/'CASE.json',c)
    archive=output.with_suffix('.tar')
    with tarfile.open(archive,'x') as tf:
        for p in sorted(output.rglob('*')):
            if p.is_file():tf.add(p,arcname=p.relative_to(output).as_posix(),recursive=False)
    return dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),case_id=c['case_id'])


if __name__=='__main__':
    import sys
    print(json.dumps(build(sys.argv[1])))
