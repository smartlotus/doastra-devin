from copy import deepcopy
import hashlib,zipfile
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.action_effect import config as prior
from research.shared_cut import config as shared

ROOT=common.ROOT;RUN=ROOT/'runs/paired_action_20261013';PLAN=ROOT/'plans/20261013_paired_action';REPORT=ROOT/'reports/paired_action_20261013'

def select_cut(a):
    import numpy as np
    eligible=[int(t) for t in a['replan_steps'] if t>0 and a['yaw_error_deg'][t]>5]
    if not eligible:raise ValueError('fixed source has no eligible positive cut')
    near=[t for t in eligible if a['dxy'][t]<=.03]
    contact=[t for t in eligible if np.any(a['ee_block_contact'][max(0,t-6):t])]
    return (near[0],'near') if near else (contact[0],'contact') if contact else (eligible[0],'approach')

def sources():
    paths=set(shared.sources())|set(prior.sources())|{'scripts/run.ps1'}
    paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'research/paired_action').glob('*.py'))
    paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'operations/paired_action').glob('*.ps1'))
    return {p:common.sha256_file(ROOT/p) for p in sorted(paths)}

def build():
    previous=prior.load();prior.validate(previous)
    if common.read_json(prior.REPORT/'RAW_AUDIT.json')['status']!='PASS':raise ValueError('audited completed predecessor required')
    cfg=deepcopy(common.read_json(ROOT/'plans/20261013_local_policy_edit_fresh/CONTRACT.json'));cfg.pop('digest')
    data=common.read_json(prior.REPORT/'DATA_MANIFEST.json');cells=[]
    for sid in sorted(data['train_resets']+data['validation_resets']):
        for seed in (6101,6102):
            key=f'base_{seed}|home|{sid}';source_run=ROOT/'runs/local_policy_edit_fresh_20261013/evaluation'
            row,a=common.episode_unit(source_run,'evaluation',key);step,phase=select_cut(a)
            if step>150 or not row['valid']:raise ValueError('unexpected fixed selection')
            identity=f'{sid}_{seed}_{step}'
            cells.append({'id':identity,'bank_key':identity,'seed':sid,'actor_seed':seed,'model':f'base_{seed}',
                'cut_step':step,'phase':phase,'split':'train' if sid in data['train_resets'] else 'validation',
                'source_run':str(source_run),'source_stage':'evaluation','source_key':key,
                'initial_state_sha256':row['initial_state_sha256'],
                'expected_camera_sha256':[{c:v['sha256'] for c,v in f.items()} for f in row['camera_receipts'][step//6]]})
    assert len(cells)==38
    cfg.update(schema='paired-action-v1',cells=cells,states=cells,arms=['base','residual'],episodes=76,
        max_forward_attempts=42,max_bank_attempts=42,max_branch_attempts=80,
        caps_hours={'bank':.5,'evaluation':.5},sources=sources(),inputs=dict(previous['inputs']),
        scope='selected developmental paired-action collection;zero optimizer/teacher updates;not a trained method',device='cuda:0')
    cfg.pop('resets',None)
    for p in (PLAN/'RESEARCH_PLAN.md',prior.REPORT/'COVERAGE_AUDIT.json',prior.PLAN/'CONTRACT.json'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['digest']=digest(cfg);return cfg

def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('paired-action contract drift')
    accepted=cfg['sources']
    for path in sorted((RUN/'source_revisions').glob('*.json')):
        revision=common.read_json(path)
        if revision['contract_digest']!=cfg['digest'] or revision['old_sources']!=accepted or not revision['user_authorization']:raise ValueError('invalid paired-action repair chain')
        if common.sha256_file(revision['verification_file'])!=revision['verification_sha256']:raise ValueError('paired-action repair proof drift')
        accepted=revision['new_sources']
    if sources()!=accepted:
        state=common.read_json(RUN/'PIPELINE_STATE.json') if (RUN/'PIPELINE_STATE.json').exists() else {}
        if state.get('status')!='COMPLETE' or state.get('contract_digest')!=cfg['digest'] or common.owner_alive(RUN) or common.owner_alive(RUN/'collection') or common.sha256_file(RUN/'RESULT.json')!=state.get('result_sha256'):
            raise ValueError('paired-action source drift requires verified append-only repair')
        revisions=sorted((RUN/'source_revisions').glob('*.json'))
        if revisions:
            manifest=common.read_json(revisions[-1]);archive=REPORT/'TERMINAL_REPAIR_SOURCE.zip';expected=manifest['source_archive_sha256']
        else:
            manifest=common.read_json(REPORT/'SOURCE_SNAPSHOT.json');archive=REPORT/'SOURCE_SNAPSHOT.zip';expected=manifest['archive_sha256']
        if common.sha256_file(archive)!=expected:raise ValueError('completed paired source archive drift')
        with zipfile.ZipFile(archive) as z:
            for p,h in accepted.items():
                if hashlib.sha256(z.read(p)).hexdigest()!=h:raise ValueError('completed paired frozen source drift:'+p)
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('paired-action input drift:'+p)

def load():return common.read_json(PLAN/'CONTRACT.json')

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing exact paired-action run retained')
    cfg=build();proof=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('matching actual GPU native acceptance required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg)
    with zipfile.ZipFile(REPORT/'SOURCE_SNAPSHOT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in cfg['sources']:z.write(ROOT/p,p)
    common.write_json(REPORT/'SOURCE_SNAPSHOT.json',{'sources':cfg['sources'],'archive_sha256':common.sha256_file(REPORT/'SOURCE_SNAPSHOT.zip')})
    return cfg
