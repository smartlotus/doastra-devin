"""CPU-only draft binding. Deliberately has no launch or model-forward action."""
from pathlib import Path
import hashlib
import json
from dataclasses import asdict
from .protocol import RULE, budget_geometry

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261015_control_induced_transfer'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def scoped(p):
    p=Path(p).resolve();p.relative_to(ROOT);return p


def build():
    prior=ROOT/'plans/20261015_student636_targeted_correction/CONTRACT_FROZEN.json'
    audit_path=ROOT/'reports/student636_targeted_correction_20261015/INDEPENDENT_AUDIT.json'
    previous_run=ROOT/'runs/student636_targeted_correction_20261015'
    audit=read(audit_path);cfg=read(prior);result=read(previous_run/'RESULT.json')
    if (audit['status']!='PASS_STUDENT636_TARGETED_CORRECTION_AUDIT' or audit['unit_count']!=12
        or sha(prior)!=audit['contract_sha256'] or sha(previous_run/'RESULT.json')!=audit['result_sha256']
        or result['status']!='COMPLETE' or result['contract_digest']!=cfg['digest']):
        raise ValueError('completed audited targeted-correction cycle required')
    endpoints={};inputs={str(p.relative_to(ROOT)):sha(p) for p in (prior,audit_path,previous_run/'RESULT.json')}
    for seed in (6101,6102):
        for arm in ('control','candidate'):
            name=f'{arm}_{seed}'
            if arm=='control':
                item=cfg['reused_controls'][name];folder=scoped(ROOT/item['run']);expected=item['sha256']
            else:
                folder=previous_run/'training'/name;r=read(folder/'RESULT.json')
                if r['status']!='COMPLETE' or r['updates']!=200 or r['contract_digest']!=cfg['digest']:raise ValueError('candidate endpoint identity')
                expected=r['endpoint_sha256']
            pointer=folder/'CHECKPOINT.json';entry=read(pointer)['current'];file=scoped(folder/entry['file'])
            if entry['step']!=200 or entry['sha256']!=expected or sha(file)!=expected:raise ValueError('fixed3800 endpoint archive differs')
            endpoints[name]={'file':file.relative_to(ROOT).as_posix(),'sha256':expected,
                             'continuation_updates':200,'actual_optimizer_steps_verified_by_prior_audit':3800}
            for p in (pointer,folder/'RESULT.json',file):inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    original=read(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    stats=scoped(original['action_stats']);relative=stats.relative_to(ROOT).as_posix()
    if cfg['input_files'].get(relative)!=sha(stats):raise ValueError('normalization no longer matches completed training')
    inputs[relative]=sha(stats)
    proposal=PLAN/'L1_CONTROL_INDUCED_RECOVERY_TRANSFER_PROPOSAL.md'
    inputs[proposal.relative_to(ROOT).as_posix()]=sha(proposal)
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in Path(__file__).parent.glob('*.py')}
    draft={'schema':'control-induced-recovery-transfer-preparation-v1','status':'DRAFT_NOT_AUTHORIZED',
           'launch_authorized':False,'execution_enabled':False,'automatic_downstream':False,
           'endpoints':endpoints,'action_stats':relative,'input_files':inputs,'sources':sources,
           'selection':asdict(RULE),'recovery_root_ids':None,'finishing_root_ids':None,
           'root_allocation_status':'NOT_RESERVED_NOT_MATERIALIZED',
           'nominal_geometry':budget_geometry(),'optimizer_updates':0,'teacher_queries':0,
           'qualification_status':'PENDING_AUTHORIZED_NATIVE_RESTORE_AND_LIVE_OBSERVATION_PROOF',
           'worker_status':'NOT_IMPLEMENTED','operator_launch_status':'UNAVAILABLE_UNTIL_FULL_VALIDATION',
           'historical_global_disjointness':'UNKNOWN',
           'finishing_sentinel_scope':'Control-success joint-goal completion on separate prospective roots; not a certified broad old-coupled skill distribution.',
           'scope':'Prospective conditional-transfer SCREEN only; no experiment, training or model operation performed by prepare.'}
    draft['digest']=hashlib.sha256(json.dumps(draft,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return draft


if __name__=='__main__':
    draft=build();path=PLAN/'CONTRACT_DRAFT.json'
    if path.exists():raise ValueError('existing preparation retained; use a new version for changed inputs')
    path.write_text(json.dumps(draft,indent=2)+'\n',encoding='utf-8')
    print({'status':draft['status'],'bound_endpoints':len(draft['endpoints']),'optimizer_updates':0,'teacher_queries':0})
