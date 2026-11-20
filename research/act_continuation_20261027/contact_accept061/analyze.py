"""Offline suffix060 receipt admission and endpoint science. Never executes replay."""
import argparse, collections, hashlib, json, math
from pathlib import Path
from .classifier import classify, SAMPLE, LENGTHS, ORDER, LIMITATIONS
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/project_status_20261028/act_contact_accept061'
SOURCE='reports/project_status_20261028/act_feedback_deploy039/actual047/measurement'
PRIOR='reports/project_status_20261028/act_contact_observe057/observe001/output/contact052'
GEO='reports/project_status_20261028/act_execution_geometry049'
SEQUENCE=[(c,t) for c in ORDER for t in range(127 if c==0 else 0,LENGTHS[c])]
CONTRACT='SUFFIX060_PRIMARY_EXACT_DXY059'
def require(ok,why):
    if not ok:raise ValueError(why)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError('NONFINITE_JSON:'+x)))
def lines(p):
    p=Path(p)
    if not p.exists():return []
    require(p.stat().st_size<=10485760,'INPUT_SIZE_CAP')
    return [json.loads(x,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('NONFINITE_JSON:'+x))) for x in p.read_text(encoding='utf8').splitlines()]
def integer(v):return type(v) is int and v>=0
def finite(v):return type(v) in (int,float) and math.isfinite(v)
def row_schema(row,suffix=True):
    keys={'case','t','post_integration_time_s','solver_substep_nominal_start_s','sample','exact_recorded_state_match','contacts'}
    if suffix:keys|={'primary_state_exact','derived_dxy_bounded','acceptance_contract'}
    require(set(row)==keys,'ROW_SCHEMA')
    require(integer(row['case']) and integer(row['t']),'ROW_INDEX_TYPE')
    require(type(row['exact_recorded_state_match']) is bool,'RAW_EXACT_NOT_BOOLEAN')
    require(row['sample']==SAMPLE and type(row['contacts']) is list,'SAMPLE_SCHEMA')
    require(all(finite(row[k]) for k in ['post_integration_time_s','solver_substep_nominal_start_s']),'TIME_SCHEMA')
    ckeys={'contact_index','geom_ids','geom_names','body_ids','body_names','jaw_block','distance_m','position_world_m','frame_rowmajor','constraint_address','dimension','force_torque_contact_frame'}
    for c in row['contacts']:
        require(set(c)==ckeys,'CONTACT_SCHEMA')
        require(integer(c['contact_index']) and type(c['constraint_address']) is int and c['constraint_address']>=-1 and c['dimension'] in (1,3,4,6) and type(c['dimension']) is int,'CONTACT_INDEX_SCHEMA')
        require(type(c['jaw_block']) is bool,'CONTACT_PAIR_BOOL')
        for k in ('geom_ids','body_ids'):require(type(c[k]) is list and len(c[k])==2 and all(integer(x) for x in c[k]),'CONTACT_IDS')
        for k in ('geom_names','body_names'):require(type(c[k]) is list and len(c[k])==2 and all(x is None or type(x) is str for x in c[k]),'CONTACT_NAMES')
        for k,n in [('position_world_m',3),('frame_rowmajor',9),('force_torque_contact_frame',6)]:require(type(c[k]) is list and len(c[k])==n and all(finite(x) for x in c[k]),'CONTACT_VECTOR:'+k)
        require(finite(c['distance_m']),'CONTACT_DISTANCE')
    if suffix:require(row['primary_state_exact'] is True and row['derived_dxy_bounded'] is True and row['acceptance_contract']==CONTRACT,'SUFFIX_CONTRACT_FLAGS')
    else:require(row['exact_recorded_state_match'] is True,'PRIOR_NOT_EXACT')
def validate(rows,r):
    require(type(r) is dict,'RESULT_SCHEMA')
    status=r.get('status');require(status in ('BOUNDED_DERIVED_REPLAY_COMPLETE','STOPPED_NO_FURTHER_REPLAY','NOT_EXECUTED_RUNTIME_OR_PREFLIGHT'),'STATUS_NOT_TERMINAL_SUFFIX060')
    require(integer(r.get('accepted_controls')) and r['accepted_controls']==len(rows),'ACCEPTED_COUNT')
    for row in rows:row_schema(row)
    require([(x['case'],x['t']) for x in rows]==SEQUENCE[:len(rows)] and len(rows)<=942,'NONPREFIX_DUPLICATE_OR_ORDER')
    if status=='NOT_EXECUTED_RUNTIME_OR_PREFLIGHT':
        require(not rows and r.get('new_model_forwards')==0 and type(r.get('reason')) is str and bool(r['reason']),'PREFLIGHT_SCHEMA')
        require(set(r)=={'status','reason','accepted_controls','new_model_forwards'},'PREFLIGHT_EXTRA_FIELDS')
        return dict(accepted=0,reserved_controls=0,reserved_physics=0,executed_unaccepted_unknown=0)
    keys={'status','new_model_forwards','training_updates','render_calls','accepted_controls','original_contact_record','prior_accepted_controls','prior_executed_controls','cumulative_executed_controls','completed_cases','native_counts','native_forward_confirmed','native_forward_total_reserved','native_forward_total_confirmed','cpu_seconds','wall_seconds'}
    if status=='STOPPED_NO_FURTHER_REPLAY':keys.add('reason');require(type(r.get('reason')) is str and bool(r['reason']),'STOP_REASON')
    require(set(r)==keys,'RESULT_SCHEMA_FIELDS')
    require(all(type(r[k]) is int and r[k]==0 for k in ('new_model_forwards','training_updates','render_calls')) and r['original_contact_record'] is False,'SCOPE_CHANGED')
    require(r['prior_accepted_controls']==127 and type(r['prior_accepted_controls']) is int and r['prior_executed_controls']==128 and type(r['prior_executed_controls']) is int,'PRIOR_COUNTS_CONFUSED')
    counts=r['native_counts'];confirmed=r['native_forward_confirmed']
    caps={'live_controls':942,'live_physics':47100,'model_constructors':6,'data_constructors':12,'scientific_reset':6,'reset_forward':6,'restore_forward':6}
    require(type(counts) is dict and not set(counts)-set(caps),'NATIVE_COUNT_KEYS')
    require(all(integer(v) and v<=caps[k] for k,v in counts.items()),'NATIVE_BUDGET')
    n=counts.get('live_controls',0);physics=counts.get('live_physics',0)
    require(len(rows)<=n<=len(rows)+1 and physics==50*n,'CONTROL_PHYSICS_ACCOUNTING')
    require(type(r['cumulative_executed_controls']) is int and r['cumulative_executed_controls']==128+n<=1070,'CUMULATIVE_COUNT')
    require(type(confirmed) is dict and not set(confirmed)-{'reset_forward','restore_forward'} and all(integer(v) and v<=counts.get(k,0) for k,v in confirmed.items()),'FORWARD_CONFIRMATION')
    for field,value in [('native_forward_total_reserved',sum(counts.get(k,0) for k in ('reset_forward','restore_forward'))),('native_forward_total_confirmed',sum(confirmed.values()))]:require(type(r[field]) is int and r[field]==value,'FORWARD_TOTAL')
    completed=r['completed_cases'];require(type(completed) is list and all(type(c) is int for c in completed) and completed==list(ORDER)[:len(completed)],'COMPLETED_CASE_ORDER')
    cumulative=0;fully=[]
    for c in ORDER:
        cumulative+=LENGTHS[c]-(127 if c==0 else 0)
        if len(rows)>=cumulative:fully.append(c)
    # A write/contact failure cannot claim a case complete; close failure can occur after append.
    require(completed==fully or (status=='STOPPED_NO_FURTHER_REPLAY' and fully and completed==fully[:-1] and len(rows)==sum(LENGTHS[c]-(127 if c==0 else 0) for c in fully)),'COMPLETED_CASE_COVERAGE')
    # Reservations occur only after that case's reset and restore returned.
    # This constrains attempted case identity without claiming physics completed.
    started=max(len(completed),len({c for c,t in SEQUENCE[:n]}))
    require(started<=counts.get('model_constructors',0)<=min(6,len(completed)+1),'CONSTRUCTOR_PROGRESS')
    require(counts.get('data_constructors',0)<=2*counts.get('model_constructors',0),'DATA_CONSTRUCTORS')
    require(counts.get('restore_forward',0)<=confirmed.get('reset_forward',0)<=counts.get('scientific_reset',0)<=counts.get('model_constructors',0),'RESET_RESTORE_ORDER')
    require(counts.get('reset_forward',0)<=counts.get('scientific_reset',0),'RESET_FORWARD_COUNT')
    if n:require(confirmed.get('restore_forward',0)>=started and counts.get('data_constructors',0)>=2*started,'RESERVATION_WITHOUT_CASE_RESTORE_OR_DATA')
    for k,cap in [('cpu_seconds',120),('wall_seconds',180)]:require(finite(r[k]) and r[k]>=0,'TIME_COUNT')
    # A terminal callback can be recorded after its cap; preserve evidence, never admit overshoot as in-budget.
    require(r['cpu_seconds']<=120 and r['wall_seconds']<=180,'RUNTIME_BUDGET_EXCEEDED')
    if status=='BOUNDED_DERIVED_REPLAY_COMPLETE':
        require(len(rows)==942 and n==942 and completed==list(ORDER),'INCOMPLETE_COMPLETE')
        require(counts==caps and confirmed=={'reset_forward':6,'restore_forward':6},'COMPLETE_NATIVE_COUNTS')
    return dict(accepted=len(rows),reserved_controls=n,reserved_physics=physics,unaccepted_reserved_controls=n-len(rows),cumulative_reserved_controls=128+n,completed_physics_not_serialized=True,executed_vs_reserved='World reserves 1 control/50 physics before execution. Failed final reservation may be partly executed; receipt does not serialize completed_physics. cumulative_executed_controls is a producer label for prior128 + new reservations, not independent proof of full execution.')
def verify_inputs(plan_path,plan_sha):
    require(sha(plan_path)==plan_sha,'PLAN_SHA_DIFFERS')
    p=read(plan_path);pins=read(Path(__file__).with_name('INPUT_PINS.json'))
    for path,digest in pins.items():require(sha(ROOT/path)==digest,'PIN_CHANGED:'+path)
    expected={k:v for k,v in pins.items() if k.startswith('research/act_continuation_20261027/contact052/') or k.startswith(SOURCE+'/') or '/contact_numeric059/' in k or '/contact_suffix060/' in k or k.endswith('/native/MANIFEST.json')}
    require(type(p.get('files')) is list and len(p['files'])==len(expected) and {x['path']:x['sha256'] for x in p['files']}==expected,'PLAN_SOURCE_BINDING')
    exact={'status':'FROZEN_SUFFIX060_PRIMARY_EXACT_DXY059','cases':list(ORDER),'max_controls':942,'max_physics_steps':47100,'accepted_prefix_controls':127,'prior_executed_controls':128,'cumulative_controls_ceiling':1070,'native_forward_caps':{'reset_forward':6,'restore_forward':6},'prior_native_forwards':{'reset_forward':1,'restore_forward':1},'cumulative_native_forward_ceiling':{'reset_forward':7,'restore_forward':7},'start_indices':{'0':127,'3':0,'4':0,'2':0,'5':0,'1':0},'cpu_seconds':120,'wall_seconds':180,'output_bytes':10485760,'new_model_forwards':0,'training_updates':0,'render_calls':0,'stop_on_primary_state_or_non_dxy_difference':True,'requires_linux_round_to_nearest':True,'prior_result_sha256':pins[PRIOR+'/RESULT.json'],'accepted_prefix_sha256':pins[PRIOR+'/CONTACTS.jsonl']}
    for k,v in exact.items():require(p.get(k)==v and type(p.get(k)) is type(v),'PLAN_SCOPE:'+k)
    return p,pins

def analyze(actual,plan,plan_sha):
    p,pins=verify_inputs(plan,plan_sha)
    rows=lines(actual/'CONTACTS.jsonl');result=read(actual/'RESULT.json');budget=validate(rows,result)
    prior=lines(ROOT/PRIOR/'CONTACTS.jsonl');pr=read(ROOT/PRIOR/'RESULT.json')
    require(len(prior)==127 and [(x['case'],x['t']) for x in prior]==[(0,t) for t in range(127)],'PRIOR_SOURCE_SEQUENCE')
    require(pr['accepted_controls']==127 and pr['native_counts']['live_controls']==128 and pr['status']=='STOPPED_NO_FURTHER_REPLAY','PRIOR_SOURCE_RECEIPT')
    for row in prior:row_schema(row,False)
    geometry={(x['case'],x['t']):x for x in lines(ROOT/GEO/'METRICS.jsonl')}
    details=[]
    for origin,data,admission in [('original057',prior,'original057_exact'),('suffix060',rows,'suffix060_bounded')]:
        for row in data:
            d=classify(row,geometry[row['case'],row['t']],admission=admission)
            d.update(source=origin,admission=admission,raw_exact_recorded_state_match=row['exact_recorded_state_match'])
            details.append(d)
    source_rows={}
    for c in ORDER:
        rr=lines(ROOT/f'{SOURCE}/case{c:02}/STEPS.jsonl');require(len(rr)==LENGTHS[c] and [x['t'] for x in rr]==list(range(LENGTHS[c])),'ORIGINAL_STEPS_SEQUENCE')
        for t,x in enumerate(rr):source_rows[c,t]=x
    for row in prior+rows:require(row['post_integration_time_s']==source_rows[row['case'],row['t']]['state_after']['time'],'SOURCE_TIME_BINDING')
    cases=[]
    for c in ORDER:
        ds=[d for d in details if d['case']==c];case=dict(case=c,observed=len(ds),expected=LENGTHS[c],categories=dict(collections.Counter(d['category'] for d in ds)),phases=dict(collections.Counter(d['phase'] for d in ds)),sources=dict(collections.Counter(d['source'] for d in ds)),events=[])
        for e in next(x for x in read(ROOT/GEO/'RESULT.json')['cases'] if x['case']==c)['events']:
            case['events'].append(dict(event=e,contact=next((d for d in ds if d['t']==e['control']),None)))
        cases.append(case)
    files=[actual/'RESULT.json',plan]+([actual/'CONTACTS.jsonl'] if (actual/'CONTACTS.jsonl').exists() else [])
    return dict(status='OFFLINE_RECEIPT_CONSISTENT_NOT_INDEPENDENT_STATE_REPLAY',suffix_status=result['status'],budget=budget,original057=dict(accepted=127,executed=128,admission='original exact rule; original rejection retained',result_sha256=pins[PRIOR+'/RESULT.json'],contacts_sha256=pins[PRIOR+'/CONTACTS.jsonl']),suffix060=dict(accepted=len(rows),admission=CONTRACT,raw_exact_true=sum(x['exact_recorded_state_match'] for x in rows),raw_exact_false=sum(not x['exact_recorded_state_match'] for x in rows)),cases=cases,input_sha256={**pins,**{str(f.resolve()):sha(f) for f in files}},limitations=[x.replace('exact replay acceptance','contract-specific replay acceptance') for x in LIMITATIONS]+['Successful060 rows omit actual states/actions: primary exact, bounded dxy and raw exact are pinned-worker assertions; not independently recomputed here. Original states/actions are hash-bound and indices/times checked.','Provider runtime/source deployment identity and rounding-mode execution are not independently verified by these output files.','Native counts reserve work before execution; failed final physics completion is unknown.','059 2138 selfchecks are original-metric arithmetic checks, not native replay. No new student training or learned capability follows from this analyzer.']),details

def report(s):
    out=['# Contact061 acceptance and scientific readout','',s['status'],f"Suffix status: {s['suffix_status']}. Original057: 127 exact accepted / 128 executed. Suffix060: {s['suffix060']['accepted']}/942 accepted under primary-exact/dxy-bounded contract; raw exact false = {s['suffix060']['raw_exact_false']}.",'','| Case | Observed/expected | Source | Endpoint behavior |','|---|---:|---|---|']
    for c in s['cases']:
        out.append(f"| {c['case']} | {c['observed']}/{c['expected']} | {c['sources']} | {c['categories']} |")
        for e in c['events']:
            d=e['contact'];out.append(f"\nCase {c['case']} event {e['event']}: "+('CONTACT NOT OBSERVED' if d is None else f"{d['category']}; block translation {d['block_motion_mm']:.6g} mm; yaw-error change {d['yaw_error_change_deg']:.6g} deg; target-EE residual {d['target_ee_after_mm']:.6g} mm."))
    out+=['','Interpretation: no endpoint jaw contact weakens only endpoint contact transmission explanations at those samples; it does not exclude transient within-control contact. Loaded contact with small translation/yaw-error change identifies a candidate transmission interval, not inadequate force or a causal controller defect. Pose-tolerance losses are descriptive and do not demonstrate learning. Unobserved suffix intervals remain unresolved.','Next scientific decision: consume the bounded suffix endpoint evidence, then choose a minimal mechanism comparison only if its loaded/motion or tolerance-event pattern distinguishes competing explanations. Do not infer a need to retrain from receipt PASS alone.','','Accounting: '+json.dumps(s['budget']),'']+['- '+x for x in s['limitations']]
    return '\n'.join(out)+'\n'
def main():
    a=argparse.ArgumentParser();a.add_argument('--actual',type=Path,required=True);a.add_argument('--plan',type=Path,required=True);a.add_argument('--plan-sha256',required=True);a.add_argument('--destination',type=Path,required=True);args=a.parse_args()
    dest=args.destination.resolve();dest.relative_to(OUT.resolve());require(not dest.exists(),'DESTINATION_EXISTS')
    try:s,d=analyze(args.actual,args.plan,args.plan_sha256)
    except (ValueError,KeyError,TypeError,OSError) as e:
        print(json.dumps(dict(status='REJECTED',reason=str(e))));return 2
    dest.mkdir();(dest/'SUMMARY.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n');(dest/'DETAILS.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');(dest/'REPORT.md').write_text(report(s),encoding='utf8');print(json.dumps(dict(status=s['status'],suffix_controls=s['suffix060']['accepted'],destination=str(dest))));return 0
if __name__=='__main__':raise SystemExit(main())
