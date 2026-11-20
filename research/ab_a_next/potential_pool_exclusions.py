"""Reserve explicit historical PushT generator intervals,not accepted-count spans.

These are potential/reserved pools,not evidence every reset was executed.
"""
import ast
import hashlib
import json
from pathlib import Path

from root_exclusion_collector import merge_ranges

DOCS={
 'p1':('plans/20261008_p1_closeout/CONTRACT.json','3f96dd3d250ffb283500f2ba8a2a5eb592c71a738c53e5d7fe3ee1790bd95d80'),
 'followup':('plans/20261009_followup_suite/CONTRACT.json','b264de37f248864825379e3179e573a821c3c2a3557f222b8aab13bf7afa1435'),
 'f4':('plans/20261010_f4_learning/CONTRACT.json','35357e8bc3950bbf50dcc4c269408d98e607f00367b5dcdb3d49b920e9257bb8'),
 'n15':('plans/20261011_late_supervision/CONTRACT.json','df2e70f9ee0966f51f8699f59ecfa08e97a96fb21dfc6a24e59c3f270a57f7e5'),
 'n24':('plans/20261012_terminal_development/CONTRACT.json','e8910391d8eb4470ff01732a5d941d131ed2cb4f14f525eb9c3bb7e012385a9b'),
 'n31':('plans/20261012_coupled_transfer/CONTRACT.json','777587243f83af373966b6b91359413bb5bc14fa2ac18285ad3cec297830fd12'),
 'n31selection':('plans/20261012_coupled_transfer/NEXT_SELECTION.json','8608ff3ca0fd9b22aaa349ac6c6c70b31497e74e6dee0375025e45152ebf3a44'),
 'n15inventory':('plans/20261011_late_supervision/SEED_INVENTORY.json','92079466866b6017b3b22268062f4c3e021438204a6ec9b75cf24c2d0e161cf2'),
 'recovery':('runs/fte_recovery_validation_20261008/VALIDATION_CONFIG.json','e9143ca3cb9ea74ce928f766c9ce2d4bf00c39f5a42eec4e6d57dfc9ce5092cb'),
 'rehearsal':('runs/fte_recovery_validation_rehearsal_20261008/VALIDATION_CONFIG.json','bd96010b3bca9ca9cda541adbec9d12482dbb06d1a76c2e0381bcd3945966e81')}
PRODUCERS={
 'research/skill_recovery/common.py':'93c6ea4f1f935dc06c5e55e6401043adfaa0fefbc70a25526b4d31ad1ec1ee91',
 'research/skill_recovery/rollout.py':'a64d6889a08c41a1933efdd97726507b8d9dbd6771d362d883ae36d65efbca81',
 'research/fte_followup/recovery_validation.py':'c2ea674cef447901229771095aa615ecac712875b23554c3729220fe3c12ac55',
 'research/p1_closeout/evaluation.py':'50958306c8d3bb7e4531a2b039d1b21766e8b9b4c55dfbf16b7aea3c97a34b93',
 'research/p1_closeout/long_term.py':'eda58d482108f3313d9308d1dc90d3fe8a87a8c7f83908dc49b423289f931981',
 'research/f4_learning/evaluate.py':'de9e5754344d6c3b4ffc43b33cf9603f2e675da04ee503f0a8b1f3e262f706ba',
 'research/late_supervision/evaluation.py':'d9278bea02018d6d68e1207e55eda7aac6af51f3b22776d4d1af3e087d7a6d7e',
 'research/followup_suite/mechanism.py':'1c85b93b5f6e6fa8e967f24140de9ff45b11acc2eb05e29cc15fbe89ad354792',
 'research/followup_suite/weighting.py':'e190cb8ee98ad5f16b61d7083f2d406dd9f82ba51473750502d3e3be4ff6c489',
 'research/coupled_transfer/config.py':'54da60d9b765e708d3da7b8b8b381325a611fac0f5745cd6151c63b3db309396',
 'research/coupled_transfer/runner.py':'73ccf0a96733104528610b902b0de66028c89a73de3241d64aeb37b4c21f3e6d',
 'research/failure_recovery/config.py':'ba44709a459b67abbd7a45f8f9669920acb8d673712a18311bfc5c28816651eb'}


def require(value,message):
    if not value:raise ValueError(message)


def pinned(project,path,digest):
    absolute=(Path(project)/path).resolve();require(absolute.is_relative_to(Path(project).resolve()),'Source outside exact project')
    body=absolute.read_bytes();require(len(body)<=1024**2 and hashlib.sha256(body).hexdigest()==digest,'Frozen pool source differs: '+path)
    return body,dict(path=path,bytes=len(body),sha256=digest)


def difference(interval,ranges):
    pieces=[list(interval)]
    for low,high in ranges:
        out=[]
        for left,right in pieces:
            if high<left or low>right:out.append([left,right]);continue
            if left<low:out.append([left,low-1])
            if high<right:out.append([high+1,right])
        pieces=out
    return pieces


def collect(task):
    task=Path(task).resolve();project=task.parents[1];docs={};proofs=[];producer_proofs=[]
    for key,(path,digest) in DOCS.items():
        body,pin=pinned(project,path,digest);docs[key]=json.loads(body);proofs.append(dict(key=key,**pin))
    for path,digest in PRODUCERS.items():
        body,pin=pinned(project,path,digest);ast.parse(body);producer_proofs.append(pin)
    require(docs['n31']['digest']==docs['n31selection']['source_contract_digest']==
        'fad69747fa3088c2446e46f8b8a864ba1781aed68dd81090585e576cee773d89','N32 producer-derived N31 contract edge differs')
    path=task/'reports/ab_a_next/ancestry_cloud_001/ANCESTRY_EXCLUSIONS.json';old_body=path.read_bytes();old=json.loads(old_body)
    prior=merge_ranges([tuple(r) for r in old['reset_family_exclusion_ranges']+old['original_unresolved_parameter_ranges_reserved_conservatively']])
    rows=[]
    def add(label,base,high,doc,selector,semantics):
        require(type(base)is int and type(high)is int and base<=high,'Typed potential pool bounds required')
        rows.append(dict(label=label,task='SO100_PUSHT',role='POTENTIAL_RESET_POOL_RESERVED',low=base,high=high,
            metadata=doc,selector=selector,range_semantics=semantics,missing_from_previous_conservative_union=difference([base,high],prior),
            actual_exposure_count_inferred=False))
    add('default_development',20261301,20261301+200,'PRODUCER_DEFAULT','common.DEV_RESET_BASE;rollout.materialize_dev_resets.max_probe',
        'Probe current seed before increment;upper endpoint can be attempted before guard raises')
    for key,phase,label in [('rehearsal','screen','recovery_rehearsal'),('recovery','screen','recovery_screen'),('recovery','confirmation','recovery_confirmation')]:
        allocation=docs[key]['phase_allocations'][phase]
        add(label,allocation['base'],allocation['base']+allocation['max_probe'],key,'$.phase_allocations.'+phase,'materialize_dev_resets inclusive potential endpoint')
    for field in ('generative_eval_base','mechanism_base','weighted_eval_base'):
        base=docs['p1']['long_term'][field]
        require(any(r['base']==base and r['span']==500 for r in docs['p1']['long_term_seed_audits']),'Explicit P1 SO100 seed audit differs')
        add('p1_'+field,base,base+500,'p1','$.long_term.'+field,'Pinned long_term producer passes max_probe=500;inclusive potential endpoint')
    for suite,field in [('g2','base_seed'),('g3','eval_base')]:
        base=docs['followup']['suite'][suite][field]
        add(suite,base,base+500,'followup','$.suite.'+suite+'.'+field,'Pinned mechanism/head_evaluation uses max_probe=500;conditional unexecuted routes remain reserved')
    e=docs['f4']['evaluation'];add('f4',e['new_base_seed'],e['new_base_seed']+e['max_probe'],'f4','$.evaluation','Pinned caller forwards new_base_seed/max_probe;inclusive potential endpoint')
    require(docs['n15']['pool']==docs['n24']['pool'],'Same N15/N24 declared pool expected')
    e=docs['n24']['pool'];add('n15_n24',e['low'],e['high'],'n24','$.pool','range(low,high+1);count only controls early acceptance termination')
    for phase in ('screen','confirmation'):
        e=docs['n31']['phases'][phase]['pool'];add('n31_'+phase,e['low'],e['high'],'n31','$.phases.'+phase+'.pool','range(low,high+1);whole potential pool reserved,not all actually attempted')
    merged=merge_ranges([tuple(r) for r in prior]+[(r['low'],r['high']) for r in rows])
    additions=[]
    for row in rows:additions.extend(row['missing_from_previous_conservative_union'])
    additions=merge_ranges([tuple(r) for r in additions])
    require(len(rows)==13 and len([r for r in rows if r['missing_from_previous_conservative_union']])==13,'Exact13 newly uncovered potential ranges expected')
    return dict(schema='ab-a-next-potential-reset-pool-exclusions-v1',status='SOURCE_BOUND_POTENTIAL_POOL_RESERVATIONS_NOT_PHYSICAL_ADMISSION',
        prior=dict(path=path.relative_to(task).as_posix(),bytes=len(old_body),sha256=hashlib.sha256(old_body).hexdigest()),
        metadata_sources=proofs,producer_sources=producer_proofs,potential_pools=rows,newly_reserved_seed_ranges=additions,
        newly_reserved_seed_count=sum(high-low+1 for low,high in additions),candidate_blocked_seed_ranges=merged,
        candidate_blocked_seed_count=sum(high-low+1 for low,high in merged),
        original_actual_reset_family_ranges=old['reset_family_exclusion_ranges'],
        original_unresolved_parameter_reservations=old['original_unresolved_parameter_ranges_reserved_conservatively'],
        policy_training_RNG_ranges_not_promoted=old['original_policy_training_rng_ranges'],
        CubePlace_second_task_not_promoted=dict(base=docs['p1']['long_term']['second_task_base'],task=docs['p1']['long_term']['second_task']),
        producer_derived_edge=dict(from_source='research/failure_recovery/config.py',to_contract=DOCS['n31'][0],
            through=DOCS['n31selection'][0],contract_digest=docs['n31']['digest'],file_sha256=DOCS['n31'][1]),
        preserved_UNKNOWN_ids=old['preserved_UNKNOWN_ids'],B_reserved_seeds=old['current_B_reserved_seeds'],
        allphysicalcomplete=False,inputs_pinned=False,new_root_ids_selected=False,old_runs_reopened=False,
        outcome_selection=False,model_loads=0,native_calls=0,provider_calls=0,automatic_replay=False,
        limitations=['Potential pools are conservative reservations,not execution denominators','This source-bound supplement doesnot prove global unregistered exposure orphysicalconfiguration independence',
            'Use native comparable configuration evidence before actualcandidate admission;differentseed/logicalhash isinsufficient'])
