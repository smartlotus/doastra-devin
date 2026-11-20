from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.baseline_stability import config as n8
from research.perception_lifecycle import config as n9
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_visual_calibration';RUN=ROOT/'runs/visual_calibration_20261011'
def sources():
    result=n9.sources()
    for folder in ('research/visual_calibration','operations/visual_calibration'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for p in ROOT.glob('*N10视觉修复复核*.bat'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    return result
def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N10 already launched')
    base=n8.load();n8.validate(base);diagnostic=common.read_json(n9.RUN/'RESULT.json')
    if diagnostic['reading']['reading']!='lifecycle_corruption_reproduced':raise ValueError('N10 requires the measured lifecycle defect')
    cfg=dict(base);cfg.pop('digest');cfg.update(schema='n10-visual-calibration-v1',run=str(RUN),sources=sources(),source_n8_digest=base['digest'],
        source_n8_run=str(n8.RUN),new_training_updates=0,new_teacher_queries=0,caps_hours={'evaluation':2.},
        camera_health=n9.load()['camera_health'],repair='bind owned auxiliary GL, free owned MjrContext before GL teardown; validate every served RGB window',
        scope='engineering repair re-evaluation on unchanged retained checkpoints and development states; not learned-method gain or independent confirmation',automatic_downstream=False)
    cfg['inputs']=dict(base['inputs'])
    for p in (n9.RUN/'RESULT.json',n9.PLAN/'CONTRACT.json',n8.RUN/'RESULT.json'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    trained={}
    for seed in base['seeds']:
        run=n8.RUN/'training'/f'seeded_{seed}';pointer=common.read_json(run/'CHECKPOINT.json')['current'];result=common.read_json(run/'RESULT.json')
        path=run/pointer['file']
        if result['endpoint_sha256']!=common.sha256_file(path) or result['updates']!=3000:raise ValueError('N8 fixed endpoint changed')
        trained[f'seeded_{seed}']={'run':str(run),'endpoint_sha256':pointer['sha256']}
        for p in (run/'RESULT.json',run/'CHECKPOINT.json',path):cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['trained']=trained;cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
    common.write_json(PLAN/'READINESS.json',{'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest'],'episodes':120,'training_updates':0});return cfg
def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N10 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N10 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N10 input drift: '+p)
