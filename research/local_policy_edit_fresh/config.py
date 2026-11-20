from copy import deepcopy
from pathlib import Path
import hashlib,zipfile
from research.skill_recovery import common
from research.p1_closeout.contract import digest,seed_audit
from research.local_policy_edit_v2 import config as prior

ROOT=common.ROOT;RUN=ROOT/'runs/local_policy_edit_fresh_20261013';PLAN=ROOT/'plans/20261013_local_policy_edit_fresh';REPORT=ROOT/'reports/local_policy_edit_fresh_20261013'
BASE=20310001;SPAN=500


def sources():
    out=prior.sources()
    for p in (ROOT/'research/local_policy_edit_fresh').glob('*.py'):out[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    return out


def build():
    old=prior.load();prior.validate(old)
    proof=common.read_json(prior.REPORT/'RAW_AUDIT.json')
    if proof['status']!='PASS' or proof['reading']['reading']!='protected_nonblended_local_signal' or common.owner_alive(prior.RUN):raise ValueError('released local signal required')
    cfg=deepcopy(old);cfg.pop('digest');cfg.pop('states');cfg.pop('historical_soft_demo_run')
    cfg.update(schema='local-policy-edit-fresh-v1',models=[f'{a}_{s}' for s in (6101,6102) for a in ('base','softself','hardself')],
        episodes=120,reset_base=BASE,reset_probe_span=SPAN,reset_count=20,max_steps=1000,
        max_forward_attempts=20440,replay_allowance=400,caps_hours={'evaluation':1.},
        scope='prospective20 new eligible home resets;paired frozen base/soft/hard per retained head;no new optimizer cohort or cross-task confirmation',sources=sources())
    for p in (PLAN/'RESEARCH_PLAN.md',prior.REPORT/'RAW_AUDIT.json',RUN/'states/RESETS_MATERIALIZED.json'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['resets']=common.read_json(RUN/'states/RESETS_MATERIALIZED.json')['resets']
    cfg['seed_audit']=seed_audit(BASE,SPAN,ignore_paths=(PLAN,REPORT,RUN))
    cfg['digest']=digest(cfg);return cfg


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('fresh frozen scientific drift')
    if sources()!=cfg['sources']:
        state=common.read_json(RUN/'PIPELINE_STATE.json') if (RUN/'PIPELINE_STATE.json').exists() else {}
        if state.get('status')!='COMPLETE' or state.get('contract_digest')!=cfg['digest'] or common.owner_alive(RUN) or common.sha256_file(RUN/'RESULT.json')!=state.get('result_sha256'):
            raise ValueError('live/unfinished fresh source drift')
        manifest=common.read_json(REPORT/'SOURCE_SNAPSHOT.json');archive=REPORT/'SOURCE_SNAPSHOT.zip'
        if common.sha256_file(archive)!=manifest['archive_sha256']:raise ValueError('completed fresh source archive drift')
        with zipfile.ZipFile(archive) as z:
            for p,h in cfg['sources'].items():
                if hashlib.sha256(z.read(p)).hexdigest()!=h:raise ValueError('completed fresh frozen source drift:'+p)
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('fresh input drift:'+p)


def load():return common.read_json(PLAN/'CONTRACT.json')


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing exact fresh run retained')
    cfg=build();native=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if native['status']!='PASS' or native['sources']!=cfg['sources']:raise ValueError('current full-reset native binding required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg
