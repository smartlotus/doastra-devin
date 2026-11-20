import zipfile
import hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.shared_cut import config as prior

ROOT=common.ROOT;RUN=ROOT/'runs/action_effect_20261013';PLAN=ROOT/'plans/20261013_action_effect';REPORT=ROOT/'reports/action_effect_20261013'


def sources():
    paths=list((ROOT/'research/action_effect').glob('*.py'))+[ROOT/p for p in ('research/p1_closeout/pipeline.py','research/skill_recovery/common.py','research/skill_recovery/cycle_control.py','research/p1_closeout/runtime.py','research/angular_supervision/runtime.py','research/baseline_stability/training.py','research/baseline_stability/control.py','research/g2_diagnostic/control.py','research/lane_provenance.py','research/shared_cut/model.py','research/local_policy_edit/model.py','research/local_policy_edit_v2/model.py')]
    paths+=list((ROOT/'operations/action_effect').glob('*.ps1'))
    return {p.relative_to(ROOT).as_posix():common.sha256_file(p) for p in paths}


def build():
    old=prior.load();prior.validate(old)
    if common.read_json(prior.REPORT/'RAW_AUDIT.json')['status']!='PASS' or common.owner_alive(prior.RUN):raise ValueError('released shared-cut source required')
    data=common.read_json(REPORT/'DATA_MANIFEST.json')
    cfg={'schema':'action-effect-v1','seed':6101,'updates':2000,'max_attempted_updates':2016,'replay_allowance':16,
         'batch':128,'lr':3e-4,'weight_decay':0.,'smooth_l1_beta':.05,'device':'cuda:0','checkpoint_every':10,
         'dataset':str(REPORT/'TRANSITIONS.npz'),'heldout':str(REPORT/'HELDOUT.npz'),'data_manifest':str(REPORT/'DATA_MANIFEST.json'),
         'label_normalization':data['label_normalization'],'train_resets':data['train_resets'],'validation_resets':data['validation_resets'],
         'excluded_reset':20310020,'caps_hours':{'training':.5},'sources':sources(),'inputs':{},
         'scope':'single fixed supervised offline action-effect prototype;actors unchanged;no RL,new rollout or teacher query'}
    for p in (REPORT/'DATA_MANIFEST.json',REPORT/'TRANSITIONS.npz',REPORT/'HELDOUT.npz',PLAN/'RESEARCH_PLAN.md',
              prior.PLAN/'NEXT_ACTION_EFFECT_PLAN.md',prior.REPORT/'RAW_AUDIT.json',prior.REPORT/'MECHANISM_ANALYSIS.json'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['inputs'].update(data['source_files'])
    # Actor bank/input identities required to reproduce held-out proposal construction.
    cfg['inputs'].update(old['inputs'])
    cfg['digest']=digest(cfg);return cfg


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('effect scientific drift')
    if sources()!=cfg['sources']:
        state=common.read_json(RUN/'PIPELINE_STATE.json') if (RUN/'PIPELINE_STATE.json').exists() else {}
        if state.get('status')!='COMPLETE' or state.get('contract_digest')!=cfg['digest'] or common.owner_alive(RUN) or common.sha256_file(RUN/'RESULT.json')!=state.get('result_sha256'):
            raise ValueError('live/unfinished effect source drift')
        manifest=common.read_json(REPORT/'SOURCE_SNAPSHOT.json');archive=REPORT/'SOURCE_SNAPSHOT.zip'
        if common.sha256_file(archive)!=manifest['archive_sha256']:raise ValueError('effect source archive drift')
        with zipfile.ZipFile(archive) as z:
            for p,h in cfg['sources'].items():
                if hashlib.sha256(z.read(p)).hexdigest()!=h:raise ValueError('effect frozen source drift:'+p)
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('effect input drift:'+p)


def load():return common.read_json(PLAN/'CONTRACT.json')


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing exact effect run retained')
    cfg=build();native=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if native['status']!='PASS' or native['sources']!=cfg['sources']:raise ValueError('native source binding required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
    with zipfile.ZipFile(REPORT/'SOURCE_SNAPSHOT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in cfg['sources']:z.write(ROOT/p,p)
    common.write_json(REPORT/'SOURCE_SNAPSHOT.json',{'sources':cfg['sources'],'archive_sha256':common.sha256_file(REPORT/'SOURCE_SNAPSHOT.zip')})
    return cfg
