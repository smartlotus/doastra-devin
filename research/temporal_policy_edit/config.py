from copy import deepcopy
import zipfile
import hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.local_policy_edit_fresh import config as prior

ROOT=common.ROOT;RUN=ROOT/'runs/temporal_policy_edit_20261013';PLAN=ROOT/'plans/20261013_temporal_policy_edit';REPORT=ROOT/'reports/temporal_policy_edit_20261013'
RESETS=(20310002,20310004,20310006,20310020,20310024)


def sources():
    out=prior.sources()
    paths=list((ROOT/'research/temporal_policy_edit').glob('*.py'))+[ROOT/'research/g2_diagnostic/control.py']
    paths+=list((ROOT/'operations/temporal_policy_edit').glob('*.ps1'))
    for p in paths:out[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    return out


def build():
    old=prior.load();prior.validate(old)
    audit=common.read_json(prior.REPORT/'RAW_AUDIT.json')
    if audit['status']!='PASS' or audit['reading']['reading']!='fresh_transfer_not_established' or common.owner_alive(prior.RUN):raise ValueError('completed released fresh result required')
    cfg=deepcopy(old);cfg.pop('digest')
    cfg.update(schema='temporal-policy-edit-v1',models=[f'{a}_{s}' for s in (6101,6102) for a in ('stateless','sequence')],
               resets=[r for r in old['resets'] if r['seed'] in RESETS],episodes=20,max_forward_attempts=3460,replay_allowance=120,
               scope='five explicitly reused developmental resets;chronological residual suffix versus contemporaneous stateless hard control;no confirmation/novelty',sources=sources())
    if tuple(r['seed'] for r in cfg['resets'])!=RESETS:raise ValueError('fixed development selection drift')
    for p in (PLAN/'RESEARCH_PLAN.md',prior.REPORT/'RAW_AUDIT.json',prior.REPORT/'COVERAGE_AND_DAMAGE.json',prior.REPORT/'MECHANISM_DIAGNOSIS.json'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['digest']=digest(cfg);return cfg


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('temporal contract drift')
    if sources()!=cfg['sources']:
        state=common.read_json(RUN/'PIPELINE_STATE.json') if (RUN/'PIPELINE_STATE.json').exists() else {}
        if state.get('status')!='COMPLETE' or state.get('contract_digest')!=cfg['digest'] or common.owner_alive(RUN) or common.sha256_file(RUN/'RESULT.json')!=state.get('result_sha256'):
            raise ValueError('live/unfinished temporal source drift')
        manifest=common.read_json(REPORT/'SOURCE_SNAPSHOT.json');archive=REPORT/'SOURCE_SNAPSHOT.zip'
        if common.sha256_file(archive)!=manifest['archive_sha256']:raise ValueError('temporal archive drift')
        with zipfile.ZipFile(archive) as z:
            for p,h in cfg['sources'].items():
                if hashlib.sha256(z.read(p)).hexdigest()!=h:raise ValueError('temporal frozen archive source drift:'+p)
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('temporal input drift:'+p)


def load():return common.read_json(PLAN/'CONTRACT.json')


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing exact temporal run retained')
    cfg=build();proof=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('matching native acceptance required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg)
    archive=REPORT/'SOURCE_SNAPSHOT.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in cfg['sources']:z.write(ROOT/p,p)
    common.write_json(REPORT/'SOURCE_SNAPSHOT.json',{'archive_sha256':common.sha256_file(archive),'sources':cfg['sources']})
    return cfg
