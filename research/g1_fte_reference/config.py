from copy import deepcopy
from pathlib import Path
import zipfile
from research.skill_recovery import common
from research.p1_closeout.contract import digest

ROOT=common.ROOT;RUN=ROOT/'runs/g1_fte_reference_20261013'
PLAN=ROOT/'plans/20261013_g1_fte_reference';REPORT=ROOT/'reports/g1_fte_reference_20261013'
ANCHOR=ROOT/'runs/g1_noise_removal_20261013/evaluation'

def sources():
    out=common.runtime_source_identity()
    paths=set(common.read_json(ROOT/'plans/20261013_chunk_mixture/CONTRACT.json')['sources'])
    paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'research/g1_fte_reference').glob('*.py'))
    paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'operations/g1_fte_reference').glob('*.ps1'))
    out.update({p:common.sha256_file(ROOT/p) for p in sorted(paths)});return out

def build():
    old=common.read_json(ROOT/'plans/20261013_chunk_mixture/CONTRACT.json')
    cfg=deepcopy(old);cfg.pop('digest');inputs=dict(old['inputs']);endpoints={}
    for s,name in ((6101,'fte_bridge_20261007'),(6102,'fte_bridge_seed6102_20261008')):
        tr=ROOT/'runs'/name;pointer=common.read_json(tr/'HEAD_POINTER_FULL.json');file=Path(pointer['checkpoint'])
        if pointer['step']!=3000 or common.sha256_file(file)!=pointer['sha256']:raise ValueError('fixed FTE full endpoint differs')
        endpoints[str(s)]={'file':str(file),'sha256':pointer['sha256'],'run':str(tr)}
        for p in (file,tr/'HEAD_POINTER_FULL.json',tr/'BRIDGE_CONFIG.json',tr/'ACTION_STATS.json'):inputs[str(p)]=common.sha256_file(p)
    anchor=common.read_json(ROOT/'runs/g1_noise_removal_20261013/RESULT.json')
    proof=common.read_json(ROOT/'reports/chunk_mixture_20261013/RAW_AUDIT.json')
    if anchor['status']!='COMPLETE' or proof['status']!='PASS' or common.sha256_file(ROOT/'reports/chunk_mixture_20261013/RAW_AUDIT.json')!=anchor['raw_audit_sha256']:raise ValueError('completed audited anchor required')
    for p in (PLAN/'RESEARCH_PLAN.md',ROOT/'plans/20261013_chunk_mixture/CONTRACT.json',ROOT/'runs/g1_noise_removal_20261013/RESULT.json',ROOT/'reports/chunk_mixture_20261013/RAW_AUDIT.json',ANCHOR/'RESULT.json'):
        inputs[str(p)]=common.sha256_file(p)
    for p in sorted((ANCHOR/'units/evaluation').glob('*')):inputs[str(p)]=common.sha256_file(p)
    cfg.update(schema='g1-fte-reference-v1',sources=sources(),inputs=inputs,endpoints=endpoints,
        models=['fte_6101','fte_6102'],episodes=40,max_forward_attempts=6800,replay_allowance=120,
        scope='fixed original regression references on inspected G1 pool;baseline calibration,not novel method or confirmation')
    for p,h in inputs.items():
        if common.sha256_file(p)!=h:raise ValueError('reference input drift:'+p)
    cfg['digest']=digest(cfg);return cfg

def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest'] or sources()!=cfg['sources']:raise ValueError('reference contract/source drift')
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('reference input drift:'+p)

def load():return common.read_json(PLAN/'CONTRACT.json')

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing reference run retained')
    cfg=build();proof=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('matching genuine reference qualification required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
    REPORT.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(REPORT/'SOURCE_SNAPSHOT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in cfg['sources']:z.write(ROOT/p,p.replace('\\','/'))
    common.write_json(REPORT/'SOURCE_SNAPSHOT.json',{'contract_digest':cfg['digest'],'sources':cfg['sources'],'archive_sha256':common.sha256_file(REPORT/'SOURCE_SNAPSHOT.zip')})
    return cfg
