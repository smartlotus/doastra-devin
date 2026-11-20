from copy import deepcopy
import zipfile
import hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.temporal_policy_edit import config as prior

ROOT=common.ROOT;RUN=ROOT/'runs/shared_cut_20261013';PLAN=ROOT/'plans/20261013_shared_cut';REPORT=ROOT/'reports/shared_cut_20261013'


def sources():
    out=prior.sources()
    paths=list((ROOT/'research/shared_cut').glob('*.py'))+[ROOT/'research/failure_recovery/runner.py',ROOT/'research/late_supervision/data.py',ROOT/'research/rotation_reference/runner.py',ROOT/'research/coupled_transfer/runner.py']
    paths+=list((ROOT/'operations/shared_cut').glob('*.ps1'))
    for p in paths:out[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    return out


def build():
    old=prior.load();prior.validate(old)
    audit=common.read_json(prior.REPORT/'RAW_AUDIT.json')
    if audit['status']!='PASS' or common.owner_alive(prior.RUN):raise ValueError('released audited temporal source required')
    key='sequence_6102|home|20310020';row,arrays=common.episode_unit(prior.RUN/'evaluation','evaluation',key)
    cfg=deepcopy(old);cfg.pop('digest')
    cfg.update(schema='shared-cut-v1',seeds=[6102],models=['base_6102','one_6102','persistent_6102'],episodes=3,
               max_forward_attempts=102,replay_allowance=11,caps_hours={'bank':.25,'evaluation':.25},
               scope='single common development bank;first-command branching,no confirmation or novelty',sources=sources(),device='cuda:0')
    cfg.pop('resets')
    state={'id':'sequence6102_20310020_cut150','model':'sequence_6102','seed':20310020,'source_run':str(prior.RUN/'evaluation'),
        'source_stage':'evaluation','source_key':key,'cut_step':150,'continuation_steps':180,
        'initial_state_sha256':row['initial_state_sha256'],
        'expected_camera_sha256':[{c:v['sha256'] for c,v in frame.items()} for frame in row['camera_receipts'][25]],
        'bank_run':str(RUN/'bank'),'bank_key':'sequence6102_20310020_cut150'}
    cfg['states']=[state];cfg['cells']=[state]
    for p in (PLAN/'RESEARCH_PLAN.md',prior.PLAN/'NEXT_SHARED_CUT_PLAN.md',prior.REPORT/'RAW_AUDIT.json',prior.REPORT/'MECHANISM_ANALYSIS.json'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    # Bind the exact source unit independently of its parent summary.
    import hashlib
    stem=hashlib.sha256(key.encode()).hexdigest()
    for ext in ('.npz','.json'):
        p=prior.RUN/'evaluation/units/evaluation'/f'{stem}{ext}';cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['digest']=digest(cfg);return cfg


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('shared-cut scientific drift')
    if sources()!=cfg['sources']:
        state=common.read_json(RUN/'PIPELINE_STATE.json') if (RUN/'PIPELINE_STATE.json').exists() else {}
        if state.get('status')!='COMPLETE' or state.get('contract_digest')!=cfg['digest'] or common.owner_alive(RUN) or common.sha256_file(RUN/'RESULT.json')!=state.get('result_sha256'):
            raise ValueError('live/unfinished shared-cut source drift')
        manifest=common.read_json(REPORT/'SOURCE_SNAPSHOT.json');archive=REPORT/'SOURCE_SNAPSHOT.zip'
        if common.sha256_file(archive)!=manifest['archive_sha256']:raise ValueError('shared-cut archive drift')
        with zipfile.ZipFile(archive) as z:
            for p,h in cfg['sources'].items():
                if hashlib.sha256(z.read(p)).hexdigest()!=h:raise ValueError('shared-cut frozen source drift:'+p)
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('shared-cut input drift:'+p)


def load():return common.read_json(PLAN/'CONTRACT.json')


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing exact shared-cut run retained')
    cfg=build();proof=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('matching native proof required')
    from .runner import materialize
    materialize(cfg)
    for p in list((RUN/'bank/units/bank').glob('*'))+list((RUN/'bank/units/first_prediction').glob('*'))+[RUN/'bank/RESULT.json',RUN/'bank/CALLS.json',REPORT/'NATIVE_ACCEPTANCE.json']:
        if p.is_file():cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg)
    with zipfile.ZipFile(REPORT/'SOURCE_SNAPSHOT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in cfg['sources']:z.write(ROOT/p,p)
    common.write_json(REPORT/'SOURCE_SNAPSHOT.json',{'archive_sha256':common.sha256_file(REPORT/'SOURCE_SNAPSHOT.zip'),'sources':cfg['sources']})
    return cfg
