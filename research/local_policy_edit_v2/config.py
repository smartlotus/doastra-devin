from pathlib import Path
from copy import deepcopy
import zipfile,hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.local_policy_edit import config as previous

ROOT=common.ROOT;RUN=ROOT/'runs/local_policy_edit_v2_20261012';PLAN=ROOT/'plans/20261012_local_policy_edit_v2';REPORT=ROOT/'reports/local_policy_edit_v2_20261012'


def sources():
    out=previous.sources()
    for p in (ROOT/'research/local_policy_edit_v2').glob('*.py'):out[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    return out


def build():
    old=previous.load();previous.validate(old)
    if common.read_json(previous.RUN/'PIPELINE_STATE.json')['status']!='COMPLETE' or common.owner_alive(previous.RUN):raise ValueError('released first pilot required')
    audit=common.read_json(previous.REPORT/'RAW_AUDIT.json')
    if audit['status']!='PASS':raise ValueError('first pilot raw audit required')
    cfg=deepcopy(old);cfg.pop('digest')
    cfg.update(schema='local-policy-edit-v2',sources=sources(),patch_file=str(REPORT/'PATCH_BANK.npz'),
        patch_rule='2x2:soft or hard d_new<d_old arbitration;teacher support or successful same-head learner support;matched16/9 additional anchors;fixed original whitening and residuals',
        models=[f'{a}_{s}' for s in (6101,6102) for a in ('harddemo','softself','hardself')],episodes=18,
        historical_soft_demo_run=str(previous.RUN/'evaluation'),scope='fixed2x2 developmental support/amplitude comparison;6 historical soft-demo anchors,18 new continuations;not independent confirmation')
    for p in [PLAN/'RESEARCH_PLAN.md',REPORT/'PATCH_BANK.npz',REPORT/'COMPILE.json',previous.REPORT/'RAW_AUDIT.json']:
        cfg['inputs'][str(p)]=common.sha256_file(p)
    for state in cfg['states']:
        for seed in (6101,6102):
            for arm in ('gated','base'):
                key=f'{arm}_{seed}|{state["id"]}';stem=__import__('hashlib').sha256(key.encode()).hexdigest()
                for suffix in ('.json','.npz'):
                    p=previous.RUN/'evaluation/units/evaluation'/(stem+suffix);cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['digest']=digest(cfg);return cfg


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('follow-up scientific digest drift')
    if sources()!=cfg['sources']:
        state=common.read_json(RUN/'PIPELINE_STATE.json') if (RUN/'PIPELINE_STATE.json').exists() else {}
        if state.get('status')!='COMPLETE' or state.get('contract_digest')!=cfg['digest'] or common.sha256_file(RUN/'RESULT.json')!=state.get('result_sha256'):raise ValueError('unfinished follow-up source drift')
        archive=REPORT/'SOURCE_SNAPSHOT.zip';manifest=common.read_json(REPORT/'SOURCE_SNAPSHOT.json')
        if common.sha256_file(archive)!=manifest['archive_sha256']:raise ValueError('completed follow-up source archive drift')
        with zipfile.ZipFile(archive) as z:
            for p,h in cfg['sources'].items():
                if hashlib.sha256(z.read(p)).hexdigest()!=h:raise ValueError('completed follow-up frozen source drift:'+p)
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('follow-up input drift:'+p)


def load():return common.read_json(PLAN/'CONTRACT.json')


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing follow-up retained')
    cfg=build();proof=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('current native proof required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg


def decide(cfg,rows):
    lookup={(r['model'],r['state_id']):bool(r['success']) for r in rows};pairs=[]
    for seed in cfg['seeds']:
        for state in cfg['states']:
            prior=common.episode_unit(cfg['historical_soft_demo_run'],'evaluation',f'gated_{seed}|{state["id"]}')[0]
            pairs.append({'seed':seed,'state_id':state['id'],'softdemo':prior['success'],**{a:lookup[(f'{a}_{seed}',state['id'])] for a in ('harddemo','softself','hardself')}})
    recover=[r for r in pairs if r['state_id']!=cfg['states'][2]['id']];retain=[r for r in pairs if r['state_id']==cfg['states'][2]['id']]
    signal=all(r['hardself'] for r in recover+retain)
    return {'reading':'protected_nonblended_local_signal' if signal else 'support_amplitude_fix_not_established',
            'pairs':pairs,'hardself_all_four_recoveries':all(r['hardself'] for r in recover),
            'hardself_old_skill_both_seeds':all(r['hardself'] for r in retain),'independent_confirmation':False,'novelty_established':False}
