import zipfile
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.paired_action import config as prior
from research.action_effect import config as original

ROOT=common.ROOT;RUN=ROOT/'runs/paired_effect_20261013';PLAN=ROOT/'plans/20261013_paired_effect';REPORT=ROOT/'reports/paired_effect_20261013'


def sources():
    paths=set(prior.sources())
    paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'research/paired_effect').glob('*.py'))
    paths.add('operations/paired_effect/entry.ps1')
    return {p:common.sha256_file(ROOT/p) for p in sorted(paths)}


def build():
    pc=prior.load();prior.validate(pc)
    state=common.read_json(prior.RUN/'PIPELINE_STATE.json');audit=common.read_json(prior.REPORT/'RAW_AUDIT.json')
    if state['status']!='COMPLETE' or audit['status']!='PASS' or audit['contract_digest']!=pc['digest'] or common.owner_alive(prior.RUN):raise ValueError('released audited pair collection required')
    old=original.load();original.validate(old)
    cfg={k:old[k] for k in ('seed','updates','max_attempted_updates','batch','lr','weight_decay','smooth_l1_beta','checkpoint_every','label_normalization','train_resets','validation_resets','excluded_reset','dataset')}
    cfg.update(schema='paired-effect-v1',arms=['pointwise','differential'],original_batch=96,pair_batch=16,pair_coefficient=1.,
        paired_dataset=str(prior.REPORT/'PAIRED_TRANSITIONS.npz'),device='cuda:0',caps_hours={'training':.5},
        min_informative=3,min_informative_resets=2,informative_threshold=.001,sources=sources(),inputs=dict(old['inputs']),
        scope='fixed offline development comparison;no actor updates,RL,teacher queries,new seeds or population confirmation')
    for p in (prior.PLAN/'RESEARCH_PLAN.md',prior.PLAN/'CONTRACT.json',prior.REPORT/'RAW_AUDIT.json',prior.REPORT/'PAIRED_TRANSITIONS.npz',PLAN/'RESEARCH_PLAN.md'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['digest']=digest(cfg);return cfg


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest'] or sources()!=cfg['sources']:raise ValueError('paired-effect identity drift')
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('paired-effect input drift:'+p)


def load():return common.read_json(PLAN/'CONTRACT.json')


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing exact paired-effect run retained')
    cfg=build();proof=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('current native proof required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
    with zipfile.ZipFile(REPORT/'SOURCE_SNAPSHOT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in cfg['sources']:z.write(ROOT/p,p)
    common.write_json(REPORT/'SOURCE_SNAPSHOT.json',{'sources':cfg['sources'],'archive_sha256':common.sha256_file(REPORT/'SOURCE_SNAPSHOT.zip')})
    return cfg
