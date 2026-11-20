"""Complete ACT-092 descriptor join for three recovered original home failures."""
from pathlib import Path
import argparse, csv, hashlib, io, json, math, tarfile
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/act_continuation_20261029/mechanism092'
BASE='reports/act_continuation_20261029/mechanism091/RESULT.json'
DRAFT='reports/act_continuation_20261029/mechanism092/RECOVERY_DRAFT.json'
ARCH='reports/project_status_20261029/continuation092/act_originals/ARCHIVES.json'
RECOVERY='reports/project_status_20261029/continuation092/act_originals/RESULT.json'
INHERIT='reports/act_continuation_20261027/recovery351/INHERITANCE002.json'
EXPECTED_UNITS={'2036103200/home/24_7102','2036103200/home/96_7101','2036103200/home/96_7102'}

def sha(b): return hashlib.sha256(b).hexdigest()
def digest(value): return sha(json.dumps(value,sort_keys=True,allow_nan=False).encode())
def read(p): return json.loads((ROOT/p).read_bytes())
def ref(p):
 p=ROOT/p if not Path(p).is_absolute() else Path(p);b=p.read_bytes();return {'path':p.relative_to(ROOT).as_posix(),'bytes':len(b),'sha256':sha(b)}
def require(x,m):
 if not x: raise ValueError(m)
def intervals(mask):
 ids=np.flatnonzero(mask).tolist();out=[]
 for i in ids:
  if out and i==out[-1][1]+1:out[-1][1]=i
  else:out.append([i,i])
 return out

def parse_archive(unit,path,expected,known,contract_sha):
 actual=ref(path);p=expected['provider'];require(actual['bytes']==p['bytes'] and actual['sha256']==p['sha256'],'archive hash '+unit)
 require(ref(expected['original_commit']['path'])==expected['original_commit']==known['original'],'COMMIT byte identity '+unit)
 commit=read(expected['original_commit']['path'])
 require(commit['unit']==unit and commit['contract_sha256']==contract_sha and commit['row']==known['row'] and commit['outcome']==known['outcome']=='FAILURE','COMMIT inherited identity '+unit)
 require(commit['files']==expected['expected_members'],'COMMIT member manifest '+unit)
 for r in expected['source_refs']: require(ref(r['path'])==r,'local receipt bytes '+unit)
 provider=read(expected['provider_receipt_path'])
 require(provider==p and sha((ROOT/expected['provider_receipt_path']).read_bytes())==commit['files']['PROVIDER.json'],'external PROVIDER identity '+unit)
 with tarfile.open(path,'r:*') as tar:
  members=tar.getmembers(); names={m.name for m in members};expected_names={'OPEN.json','OPEN_PROVIDER.json','INITIAL.json','INITIAL_PIXELS.npz','TRAJECTORY.json','EVENTS.jsonl','PIXELS.npz','RESULT.json'}
  require(len(members)==8 and names==expected_names and all(m.isfile() for m in members),'safe archive '+unit)
  raw={n:tar.extractfile(n).read() for n in expected_names}
 require(set(commit['files'])==(expected_names-{'OPEN.json'})|{'PROVIDER.json'},'exact COMMIT member inventory '+unit)
 for n,h in commit['files'].items():
  if n!='PROVIDER.json': require(sha(raw[n])==h,'member hash '+unit+' '+n)
 opened,initial,tr,result=[json.loads(raw[n]) for n in ('OPEN.json','INITIAL.json','TRAJECTORY.json','RESULT.json')]
 require(opened['unit']==unit and opened['contract_sha256']==contract_sha and result['outcome']=='FAILURE' and result['truncated'],'result '+unit)
 require(dict(result,status=result['outcome'])==commit['row']==known['row'] and result['id']==unit,'exact RESULT and inherited row '+unit)
 require(sha(raw['TRAJECTORY.json'])==expected['expected_091_trajectory_sha256'],'091 trajectory identity '+unit)
 states=tr['states'];actions=np.asarray(tr['actions'],dtype=np.float64);require(len(states)==1001 and actions.shape==(1000,2) and np.isfinite(actions).all(),'trajectory shape '+unit)
 require(states[0]==initial and digest(initial)==result['initial_sha256'],'initial state semantic digest '+unit)
 with np.load(io.BytesIO(raw['INITIAL_PIXELS.npz']),allow_pickle=False) as pixels:
  require(set(pixels.files)=={'cam_top','cam_side'},'initial pixel inventory '+unit)
  require(sha(b''.join(pixels[k].tobytes() for k in ('cam_top','cam_side')))==result['initial_pixels_sha256'],'initial pixel content digest '+unit)
 d=np.array([math.dist(s['block_xy'],s['target_xy']) for s in states]); y=np.array([abs(math.degrees(math.atan2(math.sin(s['block_yaw']-s['target_yaw']),math.cos(s['block_yaw']-s['target_yaw'])))) for s in states])
 require(np.isfinite(d).all() and np.isfinite(y).all(),'finite geometry '+unit)
 require(np.max(np.abs(d-np.array([s['dxy'] for s in states])))<1e-12 and np.max(np.abs(y-np.array([s['yaw_error_deg'] for s in states])))<1e-10,'independent geometry '+unit)
 pos=d<=.015;yaw=y<=5;joint=pos&yaw;require(not joint.any(),'unexpected joint '+unit)
 mocap=np.array([s['mocap_xy'] for s in states[1:]],dtype=np.float64);require(np.array_equal(actions,mocap),'action next-mocap '+unit)
 trace=tr['trace'];pred=tr['predictions'];require(len(trace)==1000 and len(pred)==167,'trace '+unit)
 require(np.array_equal(actions,actions.astype(np.float32).astype(np.float64)),'float32 stored actions '+unit)
 require(np.array_equal(np.array([t['action_xy_m'] for t in trace],dtype=np.float32),actions.astype(np.float32)),'served actions '+unit)
 for j,t in enumerate(trace):
  q=pred[j//6];require(t['t']==j and t['episode']==unit and t['arm']=='ACT_H6' and t['query_count']==j//6+1 and q['s']==(j//6)*6,'trace identity '+unit)
  require(t['contributions']==[dict(s=(j//6)*6,j=j%6,weight=1.0,prediction=q['chunk'][j%6])],'H6 contribution '+unit)
  require(np.allclose(t['normalized_action'],q['chunk'][j%6],rtol=2e-6,atol=2e-6),'trace chunk '+unit)
 point=lambda j:{'state_index':int(j),'dxy_m':float(d[j]),'yaw_error_deg':float(y[j]),'normalized_max':float(max(d[j]/.015,y[j]/5)),'elapsed_sim_seconds':float(states[j]['time']-states[0]['time']),'block_xy':states[j]['block_xy'],'target_xy':states[j]['target_xy'],'block_yaw':states[j]['block_yaw'],'target_yaw':states[j]['target_yaw'],'ee_xy':states[j]['ee_xy'],'mocap_xy':states[j]['mocap_xy'],'joint_state':states[j]['joint_state']}
 posi=intervals(pos);yawi=intervals(yaw);nearest=min(((abs(int(a)-int(b)),int(a),int(b)) for a in np.flatnonzero(pos) for b in np.flatnonzero(yaw)),default=None)
 category='both_separate_never_joint' if pos.any() and yaw.any() else 'position_only' if pos.any() else 'yaw_only' if yaw.any() else 'neither_component'
 return {'unit':unit,'outcome':'FAILURE','model':result['identity']['model_id'],'condition':expected['condition'],'root':int(unit.split('/')[0]),'checkpoint_sha256':result['identity']['checkpoint_sha256'],'training_step':result['identity']['step'],'descriptor_source':'ACT092 original archive','trajectory_sha256':expected['expected_091_trajectory_sha256'],'raw_descriptor_available':True,'phenotype':category,'position_state_count':int(pos.sum()),'yaw_state_count':int(yaw.sum()),'first_joint_state':None,'position_intervals':posi,'yaw_intervals':yawi,'first_yaw_state':int(np.flatnonzero(yaw)[0]) if yaw.any() else None,'tolerance_gap_controls':None if nearest is None else nearest[0],'minimum_distance_mm':float(d.min()*1000),'minimum_yaw_deg':float(y.min()),'closest_position_state':int(np.argmin(d)),'yaw_at_closest_position_deg':float(y[int(np.argmin(d))]),'closest_position':point(int(np.argmin(d))),'closest_yaw':point(int(np.argmin(y))),'final_state':point(1000),'controls':1000,'states':1001,'queries':167,'command_exact_rows':1000,'command_max_error_m':float(np.max(np.abs(actions-mocap))),'archive':actual,'original_commit':expected['original_commit'],'member_sha256':{n:sha(raw[n]) for n in sorted(raw)},'model_identity':result['identity'],'initial_sha256':digest(initial),'initial_pixel_content_sha256':result['initial_pixels_sha256'],'initial_pixel_member_sha256':sha(raw['INITIAL_PIXELS.npz'])}

def run():
 require(__import__('shutil').disk_usage(ROOT).free>=3*1024**3,'disk floor')
 base=read(BASE);draft=read(DRAFT);mapping=read(ARCH);require(set(mapping)==EXPECTED_UNITS and len(mapping)==3,'exact recovery mapping')
 require(draft['status']=='DRAFT_READY_ROOT_OWNED_GET_ONLY_NOT_EXECUTED','draft status')
 require(ref(BASE)==draft['prior091_missing_identity_source'],'fixed091 source')
 require(ref(draft['source_restore_plan']['path'])==draft['source_restore_plan'],'restore plan byte identity')
 inherited=read(INHERIT);contract=inherited['contract'];contract_sha=digest(contract)
 require(contract_sha==draft['contract_sha256'] and inherited['original_plan']==draft['source_restore_plan'],'same frozen contract')
 known={r['unit']:r for r in inherited['inherited']}
 require(len(known)==31 and Counter(r['outcome'] for r in known.values())=={'SUCCESS':12,'FAILURE':19},'original measured partition')
 unknown=set(inherited['unknown']);suffix={u['id'] if isinstance(u,dict) else u for u in inherited['eligible']};all_units={u['id'] for u in contract['units']}
 require(len(unknown)==2 and len(suffix)==351 and len(all_units)==384 and not(set(known)&unknown or set(known)&suffix or unknown&suffix) and all_units==set(known)|unknown|suffix,'384 unchanged disjoint partition')
 require(inherited['exposure_clearance'] is False and sorted(unknown)==sorted(base['unknown_units']),'UNKNOWN and exposure preserved')
 recovery=read(RECOVERY);receipts={r['unit']:r for r in recovery['objects']}
 require(recovery['status']=='THREE_ORIGINAL_ARCHIVES_FULL_BYTE_VERIFIED_PENDING_ANALYSIS' and set(receipts)==EXPECTED_UNITS,'actual original recovery receipt')
 expected={x['unit']:x for x in draft['objects']};extra=[]
 require(set(expected)==EXPECTED_UNITS and len(draft['objects'])==3,'exact draft set')
 for u in sorted(EXPECTED_UNITS):
  require(Path(mapping[u]).resolve()==Path(receipts[u]['path']).resolve(),'receipt archive path '+u)
  require(all(receipts[u][k]==expected[u]['provider'][k] for k in ('bytes','sha256')),'receipt hash '+u)
  extra.append(parse_archive(u,Path(mapping[u]),expected[u],known[u],contract_sha))
 old={r['unit']:r for r in base['joined_rows']};require(len(old)==31,'base 31')
 require(set(old)==set(known),'same accepted31 IDs')
 for u,r in old.items(): require(r['outcome']==known[u]['outcome'] and r['checkpoint_sha256']==known[u]['row']['identity']['checkpoint_sha256'],'all31 inherited outcome/model '+u)
 for x in extra:
  prior=old[x['unit']];require(prior['raw_descriptor_available'] is False and prior['trajectory_sha256']==x['trajectory_sha256'] and prior['checkpoint_sha256']==x['checkpoint_sha256'],'exact missing replacement '+x['unit'])
  old[x['unit']]=dict(prior,**x)
 rows=[old[k] for k in sorted(old)];require(len(rows)==31,'joined31')
 readable=[r for r in rows if r.get('raw_descriptor_available')];fail=[r for r in readable if r['outcome']=='FAILURE'];counts=dict(Counter(r['phenotype'] for r in fail));require(len(readable)==31 and len(fail)==19,'all31 readable');require(sum(counts.values())==19,'phenotype counts')
 # Recovered rows must match the 091 missing set and all 19 failures classify.
 require(set(r['unit'] for r in rows if r.get('phenotype')=='UNCLASSIFIED_MISSING_HOME_ORIGINAL')==set(),'no missing descriptors')
 matrix=[]
 for r in rows: matrix.append({k:r.get(k) for k in ('unit','outcome','model','condition','phenotype','raw_descriptor_available','position_state_count','yaw_state_count','first_joint_state','first_yaw_state','tolerance_gap_controls','minimum_distance_mm','minimum_yaw_deg','closest_position_state','yaw_at_closest_position_deg','controls','queries','descriptor_source')})
 require(Counter(r['outcome'] for r in rows)=={'SUCCESS':12,'FAILURE':19},'unchanged12S19F')
 result={'status':'COMPLETE_FIXED_31_ALL_ORIGINAL_DESCRIPTORS','scope':'Accepted31 measured IDs; all19 failures classified from original descriptors; no new measurement or causal/dose inference','analysis_source':ref(Path(__file__)),'base091_result':ref(BASE),'inheritance':ref(INHERIT),'contract_sha256':contract_sha,'recovery_draft':ref(DRAFT),'actual_recovery':ref(RECOVERY),'archive_mapping':ref(ARCH),'recovered_archives':[r['archive'] for r in extra],'readable_counts':dict(Counter(r['outcome'] for r in readable)),'failure_phenotypes':counts,'measured':31,'formal_denominator':384,'unknown_units':base['unknown_units'],'uncleared_historical_suffix':351,'exposure_cleared':False,'threshold_definition':base['threshold_definition'],'temporal_context_selection':base['temporal_context_selection'],'temporal_action_contexts':base['temporal_action_contexts'],'closest_position_summaries_prior28_only':base['closest_position_summaries'],'joined_rows':rows,'recovered_rows':extra,'new_measurements':0,'new_provider_calls':0,'new_model_calls':0,'new_native_calls':0,'raw_archive_reads':3,'action_next_mocap_exact_rows':sum(r['command_exact_rows'] for r in extra),'limitations':'The 28 prior readable descriptors remain those from091; three recovered originals add complete state-level pose/action checks. Prior24 full yaw interval endpoints remain unavailable. Prior28 expert nearest summaries exclude new3. No success interval reanalysis, dose effect or exposure clearance.'}
 return result,matrix

def report(result):
 lines=['# ACT-092: complete original descriptor join','','## Scope and evidence','','All 31 accepted measured IDs now have original-derived descriptors: **12 SUCCESS and 19 FAILURE**. The formal matrix remains 384: 31 measured, 2 UNKNOWN and 351 historical suffix IDs with exposure uncleared. This completion adds descriptions, not measurements or success credit. Thresholds remain simultaneous distance <=15 mm and wrapped yaw error <=5 degrees at an observed state; no hold-time rule is added.','','The three recovered archives were checked against full-byte provider receipts, original COMMIT bytes/member manifests, the inherited row and fixed 091 identity. Archive RESULT differs from the ledger row only by the ledger status annotation. Initial state sorted-JSON digest, NPZ member digest and decoded initial camera-content digest were checked separately. No extraction, provider request, model/native call, replay, training or optimizer update occurred.','','## Descriptive failure categories','']
 lines+=['| Category | Failures |','|---|---:|']+[f'| {k} | {v} |' for k,v in sorted(result['failure_phenotypes'].items())]
 lines+=['','All 19 failures are classified. Separate component hits do not constitute a joint task success; these categories describe observed geometry and cannot identify a training cause.','','## Recovered original home failures','','| Model | Phenotype | Position states | Yaw states | Minimum distance (mm) | Minimum yaw (deg) | Yaw at closest position (deg) |','|---|---|---:|---:|---:|---:|---:|']
 for r in result['recovered_rows']: lines.append(f"| {r['model']} | {r['phenotype']} | {r['position_state_count']} | {r['yaw_state_count']} | {r['minimum_distance_mm']:.6f} | {r['minimum_yaw_deg']:.6f} | {r['yaw_at_closest_position_deg']:.6f} |")
 lines+=['','Each recovered trajectory contains 1000 controls, 1001 states and 167 H6 queries. All 3000 recorded actions equal the next state mocap XY exactly. Served float32 actions, H6 contributions and normalized chunk selection agree with the archived predictions. Reconstructed geometry agrees with saved distances/yaw values. These checks reduce action-record alignment and measurement ambiguity for these three cases, but do not exclude other implementation defects.','','## Research interpretation','','Student behavior: the accepted sample contains 12 complete pose reaches. The 19 failures exhibit the component patterns above; the recovered cases show which component was reached and where the closest-position state still misses yaw. This is limited to the accepted development IDs and endpoints. It does not demonstrate generalization across the 384 matrix, a dose advantage, successful learning in every condition, or a novel method.','','Failure explanation: simultaneous pose completion is missing in these 19 trajectories. A purely missing-descriptor explanation for their classification is resolved. Data coverage, representation, optimization and closed-loop distribution shift remain unresolved alternatives; component crossings and temporal separation are observations, not causal mechanisms.','','Next budget: reuse these fixed original descriptors and existing expert projections first. A bounded offline comparison of the three recovered closest-position states with the already fixed expert pool can determine whether pose-plus-end-effector support differs from pose-only support before considering another training allocation. Proposed increment: three student anchors, the existing 96 expert projections, zero provider/model/native calls and zero updates. Freeze the comparison and a finite CPU wall budget before execution. Stop after reporting those three anchors; no full evaluation or UNKNOWN replay is justified by descriptor completion alone. This next comparison was not executed here.','','## Implementation and verification','','Replaced an always-true COMMIT placeholder with exact row/contract/member identity checks; corrected hashing a dictionary to the original sorted-JSON digest; checked the external PROVIDER member outside the tar; retained full 091 rows and model/trace identity; reused the actual temporal-action-context array; validated actual recovery receipt and unchanged global partition. RESULT.json retains full rows; JOINED.csv is the compact 31-row view. --verify-only recomputes archives, identities, geometry, CSV and this report without writing. VERIFICATION.json records its actual output.','','The 3 GiB disk reserve is required before analysis and immediately before writing. The exact prior 091 result is pinned by the recovery draft. Prior 28 descriptions and prior 6 temporal contexts are reused, not re-read as original archives; prior expert summaries cover only those 28. No causal intervention, success-interval reanalysis, provider reconciliation, exposure clearance or runtime/learning test is claimed. Shared handoff and Git are Root-owned.','']
 return '\n'.join(lines)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify-only',action='store_true');args=parser.parse_args();result,matrix=run()
    if args.verify_only:
        require(result==read(OUT/'RESULT.json'),'result unchanged')
        with open(OUT/'JOINED.csv',newline='',encoding='utf8') as f:
            actual=list(csv.DictReader(f))
        require(actual==[{k:'' if v is None else str(v) for k,v in row.items()} for row in matrix],'csv unchanged')
        require((OUT/'REPORT.md').read_text(encoding='utf8')==report(result),'report unchanged')
        print(json.dumps({'verification':'PASS','command':'python -B research/act_continuation_20261029/mechanism092/analyze.py --verify-only','analysis_source':ref(Path(__file__)),'outputs':{n:ref(OUT/n) for n in ('RESULT.json','JOINED.csv','REPORT.md')},'recomputed_archive_count':3,'recomputed_controls':3000,'recomputed_states':3003,'recomputed_queries':501,'readable_counts':result['readable_counts'],'failure_phenotypes':result['failure_phenotypes'],'measured':31,'denominator':384,'unknown':2,'suffix_exposure_uncleared':351,'new_provider_model_native_calls':0}));return
    require(__import__('shutil').disk_usage(ROOT).free>=3*1024**3,'disk floor before writing')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'RESULT.json').open('x',encoding='utf8') as f: f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with open(OUT/'JOINED.csv','x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(matrix[0]));w.writeheader();w.writerows(matrix)
    with (OUT/'REPORT.md').open('x',encoding='utf8') as f: f.write(report(result))
    print(json.dumps({'status':result['status'],'failure_phenotypes':result['failure_phenotypes']}))
if __name__=='__main__':main()
