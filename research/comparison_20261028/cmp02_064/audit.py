"""CMP02 incremental CPU audit. No model, data archive, provider, or shared writes."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import ast, argparse, copy, hashlib, importlib.util, json, math, re
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
BASE_OUT = ROOT / 'reports/project_status_20261028/cmp02_064'
SOURCES = {}
def load(rel):
    p = ROOT / rel
    if p.stat().st_size > 2_000_000: raise ValueError('Bounded small-file reader only')
    b=p.read_bytes(); SOURCES[rel]={'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
    return json.loads(b.decode('utf-8-sig')) if p.suffix=='.json' else b.decode('utf-8-sig')
def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def module(rel):
    load(rel)
    spec=importlib.util.spec_from_file_location('probe_'+Path(rel).stem,ROOT/rel)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
# Equality is necessary but not sufficient. Missing fields never compare equal as evidence.
COMMON_FIELDS=('raw_identity','split_identity','stats_identity','state_semantics','action_semantics','input_permissions','timing','sampler','evaluation_identity')
def qualify(left,right):
    result={}
    for k in COMMON_FIELDS:
        a,b=left.get(k),right.get(k)
        result[k]='UNVERIFIED' if a is None or b is None else 'MATCH' if a==b else 'DIFFERENT'
    result['actual_consumer']= 'VERIFIED' if left.get('consumer_verified') is True and right.get('consumer_verified') is True else 'UNVERIFIED'
    result['raw_bytes']= 'VERIFIED' if left.get('raw_bytes_verified') is True and right.get('raw_bytes_verified') is True else 'UNVERIFIED'
    result['real_action_qualification']='VERIFIED' if left.get('real_action_qualified') is True and right.get('real_action_qualified') is True else 'UNVERIFIED'
    return {'admitted':all(v in ('MATCH','VERIFIED') for v in result.values()),'criteria':result,
            'architecture_causality_established':False}
def small_action(action):
    a=np.asarray(action,dtype=float)
    if a.shape!=(4,) or not np.isfinite(a).all() or (np.abs(a)>1).any():raise ValueError('B1 legal normalized action4 required')
    return {'xyz_delta_m':(a[:3]*.008).tolist(),'gripper':'close' if a[3]>0 else 'open' if a[3]<0 else 'neutral'}
def reject(fn):
    try: fn()
    except ValueError:return True
    return False

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--revision',default='revision001')
    args=parser.parse_args()
    if not re.fullmatch(r'revision[0-9]{3,}',args.revision):raise ValueError('Named revision required')
    OUT=BASE_OUT/args.revision
    if OUT.exists():raise FileExistsError('Evidence revision exists; choose a new revision')
    act=load('research/pusht_formal_act_20261024/data_manifest.json')
    split=load('plans/20261018_smolvla_small_adaptation_pilot/EPISODE_SPLITS.json')
    ss=load('plans/20261018_smolvla_small_adaptation_pilot/TRAIN_ONLY_STATS.json')
    sc=load('reports/smolvla_base250_20261023_tls10/source/PILOT_CONTRACT.json')
    prefix='.runtime/b1_remaining_20261024/integration003/package/evidence/'
    bs=load(prefix+'STATS.json');base=load(prefix+'BASE30_IDS.json');tr=load(prefix+'TRANSFORM_RESULT.json')
    pool=load('reports/branch1_fresh_final5_20261023/POOL120_SELECTION.json')
    prior=load('reports/project_status_20261028/comparison040/inputs/INPUT_COMPARISON.json')
    costs=load('reports/project_status_20261028/comparison040/costs/RESULTS_COSTS.json')
    spec041=load('reports/b1_second_task_20261028/smol_adapter041/TASK_ADAPTER_SPEC.json')
    receipt041=load('reports/b1_second_task_20261028/smol_adapter041/VERIFICATION.json')
    receipt042=load('reports/b1_second_task_20261028/smol_native042/VERIFICATION.json')
    load('research/b1_second_task_20261028/smol_adapter041/adapter.py')
    load('research/b1_second_task_20261028/smol_native042/wiring.py')
    load('reports/b1_second_task_20261028/smol_native042/REPORT.md')
    load('reports/b1_second_task_20261028/smol_dependency054/REPORT.md')
    budget056=load('reports/b1_second_task_20261028/smol_acquisition056/BUDGET.json')
    # Read and fingerprint actual implementation; never import model or simulation modules.
    av=module('research/pusht_formal_act_20261024/portable_unit/vendor_data.py')
    cm=module('research/b1_formal30_20261024/cubeplace_unit/control_memory.py')
    bsource=load('research/b1_formal30_20261024/cubeplace_unit/vendor_data.py')
    load('research/b1_formal30_20261024/cubeplace_unit/adapter.py')
    load('extensions/manipulation_lab/src/manipulation_lab/env.py')
    assignment=next(n for n in ast.parse(bsource).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TASK_REFERENCE_CONTRACTS' for t in n.targets))
    goal=ast.literal_eval(assignment.value)['goal_position_v1']
    raw=load('reports/project_status_20261028/act_recovery037/ROWS.jsonl')
    rows=[json.loads(x) for x in raw.splitlines() if x]
    predictions=np.asarray([r['predicted_absolute_xy_m'] for r in rows],dtype=np.float32)
    z=av.normalize(predictions,act['stats']['action']);back=av.unnormalize(z,act['stats']['action'])
    # This is a real saved-prediction arithmetic probe, not supervised fit or live inference.
    roundtrip_error=float(np.max(np.abs(back-predictions)))
    wrong=av.unnormalize(z,ss['stats']['action'])
    wrong_error=float(np.max(np.abs(wrong-predictions)))
    actions=np.asarray([[.5,-.25,1.,1.],[-1.,.5,-.25,-1.],[0.,0.,0.,1.]],dtype=np.float32)
    memory=cm.causal_channels(actions);changed=actions.copy();changed[1:]*=-1
    causal_prefix=np.array_equal(memory[:2],cm.causal_channels(changed)[:2])
    live=cm.ControlMemory('executed_target_v1');live.commit(actions[0]);live.commit(actions[1])
    window,pad=av.action_window(predictions[0],15,16)
    x=np.asarray(bs['observation.state']['mean'])
    bstate=np.concatenate(((x-x)/np.asarray(bs['observation.state']['std']),
        (np.asarray(goal['center'])-np.asarray(goal['center']))/goal['scale'],memory[2]))
    act_binding=dict(raw_identity=act['data']['pool_contract_id'],split_identity=digest({'train':act['data']['large_episode_ids'],'development':act['experiment']['evaluation_root_ids']}),stats_identity=digest(act['stats']),state_semantics='joint5 pre-action',action_semantics='absolute XY metres',input_permissions='dual RGB224 + joint5',timing='N+1/N H16 execute6',sampler='condition then episode then frame',evaluation_identity=digest(act['experiment']['evaluation_root_ids']),consumer_verified=True,raw_bytes_verified=False,real_action_qualified=None)
    smol_binding=dict(raw_identity=digest(split['data_files_sha256']),split_identity=digest(split['episode_ids']),stats_identity=digest(ss['stats']),state_semantics='joint5 pre-action',action_semantics='absolute XY metres',input_permissions='dual RGB224 + joint5 + fixed language',timing=None,sampler=None,evaluation_identity=digest(sc['roots']),consumer_verified=None,raw_bytes_verified=False,real_action_qualified=None)
    b1_binding=dict(raw_identity=tr['export']['dataset_contract_id'],split_identity=digest({'base30':base['root_ids'],'train120':pool['selected120_roots']}),stats_identity=digest(bs),state_semantics='joint6 + reset goalXY + strictly past executed target displacement3',action_semantics='deltaXYZ normalized x .008m; positive gripper closes',input_permissions='dual RGB128; simulator reset goal geometry; no current object/contact',timing='N+1/N H16 execute4 control10Hz',sampler='episode then frame uniform',evaluation_identity=None,consumer_verified=True,raw_bytes_verified=False,real_action_qualified=None)
    proposed=dict(raw_identity=spec041['binding']['expected_actual_data_contract_id'],
        split_identity=None,stats_identity=None,state_semantics=b1_binding['state_semantics'],
        action_semantics=b1_binding['action_semantics'],input_permissions=b1_binding['input_permissions']+'; fixed task language',
        timing='N+1/N H16 execute4 control10Hz',sampler=None,evaluation_identity=None,
        consumer_verified=receipt042['real_native_processor'],
        real_action_qualified=spec041['qualification']['real_small_action'],
        raw_bytes_verified=spec041['binding']['actual_full120_read'],
        actual_implementation='research/b1_second_task_20261028/smol_adapter041/adapter.py',
        task_text=spec041['task'],cpu_implemented=['state11/action4','H16/H4','RGB inverse','strictly past memory','masked first4 coordinate loss','32-dimension padding','action inverse'],
        native_wiring='research/b1_second_task_20261028/smol_native042/wiring.py',
        implementation_status=spec041['status'])
    fixtures={k:'fixture-'+k for k in COMMON_FIELDS};fixtures.update(consumer_verified=True,raw_bytes_verified=True,real_action_qualified=True)
    mutation=copy.deepcopy(fixtures);mutation['raw_identity']='different-source'
    missing=copy.deepcopy(fixtures);missing['stats_identity']=None
    unqualified=copy.deepcopy(fixtures);unqualified['real_action_qualified']=False
    checks={
      'real_ACT384_prediction_roundtrip_below_1e-7m':roundtrip_error<1e-7,
      'wrong_Smol166_stats_detectable_above_1mm':wrong_error>.001,
      'terminal_anchor_rejected':reject(lambda:av.action_window(predictions[0],16,16)),
      'tail_mask_one_real_fifteen_padding':pad.tolist()==[False]+[True]*15 and np.array_equal(window[0],predictions[0,15]),
      'B1_future_action_changes_do_not_change_past_channels':causal_prefix,
      'B1_online_memory_matches_batch_past':bool(np.allclose(live.channel(),memory[2],atol=1e-8,rtol=0)),
      'B1_zero_reset_memory':bool(np.all(memory[0]==0)),
      'B1_state11_without_object_pose':len(bstate)==11 and np.all(bstate[:8]==0),
      'B1_out_of_range_rejected':reject(lambda:cm.causal_channels([[0,0,0,1.01]])),
      'B1_nonfinite_rejected':reject(lambda:small_action([0,0,float('nan'),1])),
      'B1_wrong_action_dimension_rejected':reject(lambda:small_action([0,0])),
      'fixture_fully_evidenced_identity_admitted':qualify(fixtures,fixtures)['admitted'],
      'same_shapes_different_raw_rejected':not qualify(fixtures,mutation)['admitted'],
      'two_missing_stats_not_equality_evidence':not qualify(missing,missing)['admitted'],
      'prepared_second_model_not_real_qualification':not qualify(fixtures,unqualified)['admitted'],
      'actual041_expected_contract_matches_B1_export':spec041['binding']['expected_actual_data_contract_id']==tr['export']['dataset_contract_id'],
      'actual041_042_receipts_keep_native_unqualified':receipt041['exit_code']==0 and not receipt042['real_native_processor'] and not spec041['qualification']['real_small_action'],
      'actual_ACT96_Smol166_not_merged':not qualify(act_binding,smol_binding)['admitted'],
      'B1_second_model_preparation_not_admitted':not qualify(b1_binding,proposed)['admitted'],
    }
    checks={k:bool(v) for k,v in checks.items()}
    result={'schema':'cmp02_064.incremental.v1','status':'CPU_SEMANTICS_AUDIT_COMPLETE_NOT_COMMON_MODEL_QUALIFIED',
      'consumed_prior':{'input_audit_checks':len(prior['checks']),'cost_observed_utc':costs['observed_utc'],'cost_rows':len(costs['rows']),'cost_scope':'Historical snapshot only; excludes subsequent asset acquisition, retries, compilation and leases. Never current cumulative billing.'},
      'checks':checks,'numpy_version':np.__version__,'probes':{'real_saved_prediction_count':len(rows),'ACT_roundtrip_max_abs_m':roundtrip_error,'wrong_Smol_stats_max_abs_m':wrong_error,'B1_fixture_state11':bstate.tolist(),'B1_fixture_memory':memory.tolist(),'B1_fixture_command':small_action(actions[0])},
      'bindings':{'ACT96':act_binding,'Smol_historical166':smol_binding,'B1_ACT_second_task':b1_binding,'B1_Smol041_actual_CPU_implementation':proposed},
      'comparison':{'ACT96_vs_Smol166':qualify(act_binding,smol_binding),'B1_ACT_vs_prepared_second_model':qualify(b1_binding,proposed)},
      'split_status':{'ACT':{'train':len(act['data']['large_episode_ids']),'fit_stats':len(act['data']['normalization_fit_ids']),'development':len(act['experiment']['evaluation_root_ids']),'independent_confirmation':'NOT_ESTABLISHED'},'Smol':{'train':len(split['episode_ids']['train']),'validation':len(split['episode_ids']['validation']),'historical_sealed_test':len(split['episode_ids']['sealed_test']),'independent_confirmation':split['not_independent_confirmation']},'B1':{'train':len(pool['selected120_roots']),'fit_stats':len(base['root_ids']),'monitor_only':{'count':None,'source':'comparison040 inherited historical9; no source ID list read in this increment'},'independent_confirmation':'NOT_ESTABLISHED; reserved metadata is not confirmation evidence'}},
      'existing_second_model_evidence':{'spec041':spec041,'verification041_observed':receipt041['observed_utc'],'verification042_observed':receipt042['observed_utc'],'native_processor042':receipt042['real_native_processor'],'dependency054':'no safe exclusions; no native acceptance','acquisition056_budget':budget056,'budget056_scope':'asset acquisition bytes only; not billed money/GPU time or current account balance'},
      'priors':{r['id']:r.get('prior') for r in prior['table'] if r.get('prior')},
      'limits':['No raw RGB/archive rehash or stats refit; original manifest identity is not newly verified raw bytes.','B1 command/state probes are synthetic CPU arithmetic; no native step or second model consumer qualification.','ACT raw saved predictions are no new inference and no closed-loop behavior.','No architecture causal inference: raw, split, permission, timing, prior, exposure and evaluation differ or remain unverified.','B1 actual041 language/padding/loss/inverse CPU implementation exists; full120 parent/raw binding, native processor and real action qualification remain unestablished.','Cost snapshot is 040 only; latest Smol asset preparation does not establish free work or completed training.']}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    (OUT/'INPUT_HASHES.json').write_text(json.dumps(SOURCES,indent=2)+'\n',encoding='utf8')
    assert all(checks.values()),checks
    print(json.dumps({'checks_passed':len(checks),'sources':len(SOURCES),'prediction_count':len(rows),'roundtrip_max_m':roundtrip_error,'wrong_stats_max_m':wrong_error}))
if __name__=='__main__':main()

