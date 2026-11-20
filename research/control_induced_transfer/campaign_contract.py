"""Prepare/validate a prospective bounded screen without starting a simulator."""
import hashlib
import json
from pathlib import Path
from research.skill_recovery import common
from . import prepare
from .protocol import RULE
from dataclasses import asdict

DRAFT=prepare.PLAN/'TRANSFER_CONTRACT_DRAFT.json'


def digest(c):return hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build():
    from .campaign import RUN,CAPS
    base=prepare.build();old=common.read_json(prepare.PLAN/'NATIVE_CONTRACT.json')
    audit=common.ROOT/'reports/control_induced_transfer_qualification_20261015/SAVED_AUDIT.json'
    receipt=common.read_json(audit)
    if receipt['status']!='PASS_SAVED_NATIVE_QUALIFICATION_AUDIT':raise ValueError('native saved audit required')
    if receipt['contract_sha256']!=common.sha256_file(prepare.PLAN/'NATIVE_CONTRACT.json'):raise ValueError('native proof identity differs')
    prior=common.read_json(common.ROOT/'plans/20261015_student636_targeted_correction/CONTRACT_FROZEN.json')
    old_learning=common.read_json(common.ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    excluded=sorted({int(s['seed']) for s in prior['states']})
    excluded_hashes=[]
    for s in prior['states']:
        row,_=common.episode_unit(s['source_run'],s['source_stage'],s['source_key'])
        excluded_hashes.append(row['initial_state_sha256'])
    roots={'recovery':list(range(2161015000,2161015024)),
           'finishing_sentinel':list(range(2161015024,2161015036))}
    if set(sum(roots.values(),[])) & set(excluded):raise ValueError('known root overlap')
    sources={Path(p).as_posix():common.sha256_file(common.ROOT/p) for p in old['sources']}
    sources.update({p.relative_to(common.ROOT).as_posix():common.sha256_file(p) for p in Path(__file__).parent.glob('*.py')})
    sources['operations/control_induced_transfer/entry.ps1']=common.sha256_file(common.ROOT/'operations/control_induced_transfer/entry.ps1')
    for prefix,suffix in (('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')):
        p=common.ROOT/(prefix+'纠偏迁移筛查'+suffix+'.bat');sources[p.relative_to(common.ROOT).as_posix()]=common.sha256_file(p)
    inputs=dict(base['input_files']);inputs[audit.relative_to(common.ROOT).as_posix()]=common.sha256_file(audit)
    sources_snapshot=common.ROOT/'reports/control_induced_transfer_qualification_20261015/SOURCE_SNAPSHOT.zip'
    if common.sha256_file(sources_snapshot)!=receipt['source_archive_sha256']:raise ValueError('native archived source differs')
    inputs[sources_snapshot.relative_to(common.ROOT).as_posix()]=common.sha256_file(sources_snapshot)
    c={'schema':'control-induced-transfer-screen-v1','status':'PREPARED_NOT_AUTHORIZED',
       'run':RUN.relative_to(common.ROOT).as_posix(),'caps':CAPS,'root_ids':roots,
       'excluded_known_root_seeds':excluded,'excluded_initial_state_sha256':sorted(set(excluded_hashes)),
       'root_independence_scope':'Level B prospective IDs, two fixed heads share roots; only the explicitly pinned known-state exclusions are certified. Global historical physical/teacher-pretraining disjointness UNKNOWN.',
       'endpoints':base['endpoints'],'action_stats':base['action_stats'],'inputs':inputs,'sources':sources,
       'native_resources':old['native_resources'],'teacher_resources':old['teacher_resources'],
       'selection':asdict(RULE),'camera_health':old_learning['camera_health'],'recovery_target_per_seed':12,'sentinel_target_per_seed':8,
       'reading_rule':{'both_seeds_required':True,'recovery_min_net_wins':4,'recovery_max_losses':1,'sentinel_max_losses':0},
       'time_is_advisory':True,'launch_authorized':False,'authorization_source':None,
       'optimizer_updates':0,'teacher_queries':0,'automatic_downstream':False,
       'pause_boundary':'Complete current at-most1000-control episode; committed units skipped, uncommitted attempts charged. Unknown in-flight prediction blocks automatic replay.',
       'scope':'Small conditional-transfer screen, not independent full-task efficacy, broad retention noninferiority or novel-method validation.'}
    c['digest']=digest(c);return c


def validate(c,authorized=False):
    from .campaign import RUN,CAPS
    if c['digest']!=digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('contract digest differs')
    if c['run']!=RUN.relative_to(common.ROOT).as_posix() or c['caps']!=CAPS or c['selection']!=asdict(RULE):raise ValueError('frozen geometry differs')
    roots=c['root_ids'];all_ids=roots['recovery']+roots['finishing_sentinel']
    if len(roots['recovery'])!=24 or len(roots['finishing_sentinel'])!=12 or len(set(all_ids))!=36:raise ValueError('fixed distinct root sequences required')
    if any(type(n) is not int or not 0<=n<2**32 for n in all_ids) or set(all_ids)&set(c['excluded_known_root_seeds']):raise ValueError('known root collision')
    for p,h in {**c['inputs'],**c['sources']}.items():
        path=(common.ROOT/p).resolve();path.relative_to(common.ROOT)
        if common.sha256_file(path)!=h:raise ValueError('input/source changed:'+p)
    for p,h in {**c['native_resources'],**c['teacher_resources']}.items():
        if common.sha256_file(p)!=h:raise ValueError('designated read-only resource changed:'+p)
    if authorized and (c['launch_authorized'] is not True or not c['authorization_source']):raise ValueError('explicit launch authority required; preparation does not launch')
    return c
