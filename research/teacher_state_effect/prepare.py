"""Bind saved physical action proposals and historical prefix, no simulation."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/teacher_state_effect_20261014'
PLAN=ROOT/'plans/20261014_teacher_state_effect'
MODELS=['control_6101','candidate_6101','candidate_6102','control_6102']
CUT=636
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    if (REPORT/'INPUT_PREPARATION.json').exists():raise ValueError('existing preparation retained')
    inputs={}
    def pin(p):
        p=Path(p);p=p if p.is_absolute() else ROOT/p;p=p.resolve();p.relative_to(ROOT)
        inputs[p.relative_to(ROOT).as_posix()]=sha(p);return p
    def unit(run,stage,key):
        base=Path(run)/'units'/stage/hashlib.sha256(key.encode()).hexdigest()
        receipt=read(pin(base.with_suffix('.json')));p=pin(base.with_suffix('.npz'))
        assert receipt['arrays_sha256']==sha(p)
        with np.load(p,allow_pickle=False) as f:a={k:f[k].copy() for k in f.files}
        return receipt['row'],a
    old=read(pin('plans/20261012_recovery_learning/CONTRACT.json'))
    for f,s in old['sources'].items():assert sha(ROOT/f)==s,'old N33 source drift: '+f
    assert read(pin('reports/recovery_learning_20261012/N33_RAW_AUDIT.json'))['status']=='PASS'
    b=next(c for c in old['states'] if c.get('reset_seed')==20300005)
    source_row,source=unit(b['source_run'],b['source_stage'],b['source_key'])
    prefixbase=Path(b['source_run'])/'units'/b['source_stage']/hashlib.sha256(b['source_key'].encode()).hexdigest()
    assert sha(prefixbase.with_suffix('.npz'))==b['source_npz_sha256']
    assert sha(prefixbase.with_suffix('.json'))==b['source_receipt_sha256']
    teacher_row,teacher=unit(ROOT/'runs/failure_recovery_20261012/evaluation','evaluation',b['id']+'|teacher')
    assert teacher_row['success'] and teacher_row['steps']==645
    assert np.array_equal(teacher['action_xy'][:600],source['action_xy'][:600])
    manifest=read(pin('reports/failure_recovery_20261012/SUPERVISION_MANIFEST.json'))
    s=next(s for s in manifest['samples'] if s['reset_seed']==20300005 and s['step']==CUT)
    p=pin(s['query_file']);receipt=read(pin(s['receipt_file']))
    assert sha(p)==s['query_sha256'] and sha(Path(s['receipt_file']))==s['receipt_sha256']
    with np.load(p,allow_pickle=False) as f:q={k:f[k].copy() for k in f.files}
    assert np.array_equal(q['label'],q['teacher_raw_chunk'][1:7])
    assert np.array_equal(q['label'],teacher['action_xy'][CUT:CUT+6]) and s['valid_lanes']==6
    fit=read(pin('plans/20261014_recovery_path_fit/CONTRACT.json'))
    assert read(pin('runs/recovery_path_fit_20261014/PIPELINE_STATE.json'))['status']=='COMPLETE'
    assert read(pin('reports/recovery_path_fit_20261014/SAVED_ARRAY_AUDIT.json'))['status']=='PASS'
    assert read(pin('reports/recovery_path_fit_20261014/INDEPENDENT_ANALYSIS.json'))['status']=='PASS'
    assert read(pin('webhelp/chatgpt_review/recovery_path_fit_decision_20261014_v1/capture.json'))['input_drift_at_capture']==[]
    pin('webhelp/chatgpt_review/recovery_path_fit_decision_20261014_v1/response.md')
    pin('webhelp/chatgpt_review/recovery_path_fit_decision_20261014_v1/LOCAL_REVIEW.md')
    proposals=[q['label'].copy()]
    for m in MODELS:
        p=pin(ROOT/'runs/recovery_path_fit_20261014'/(m+'.npz'));r=read(pin(p.with_suffix('.json')))
        assert r['sha256']==sha(p) and r['digest']==fit['digest']
        with np.load(p,allow_pickle=False) as f:
            i=int(np.flatnonzero(f['teacher_steps']==CUT)[0]);assert i==6
            assert f['masks'][i].all();proposals.append(f['physical_prediction'][i].copy())
    proposals=np.asarray(proposals,dtype=np.float32)
    assert proposals.shape==(5,6,2) and np.isfinite(proposals).all()
    # These are physical XY targets, not normalized loss coordinates.
    arrays={'prefix_action_xy':teacher['action_xy'][:CUT].copy(),'proposals_physical_xy':proposals}
    for k in ('block_xy','target_xy','ee_xy','joint_state','dxy','yaw_error_deg','signed_yaw_error_deg'):
        arrays['expected_teacher__'+k]=teacher[k][:CUT+7].copy()
    REPORT.mkdir(parents=True,exist_ok=True);PLAN.mkdir(parents=True,exist_ok=True)
    datafile=PLAN/'SAVED_INPUTS.npz'
    with datafile.open('xb') as f:np.savez_compressed(f,**arrays)
    proof={'status':'PASS_SAVED_INPUTS_ONLY','inputs':inputs,'data_sha256':sha(datafile),
        'source_sha256':sha(Path(__file__)),'case':b,'teacher_cut':CUT,'teacher_end':642,
        'arms':['teacher',*MODELS],'source_controls':600,'teacher_prefix_controls':36,
        'proposed_branch_controls':30,'new_inference':0,'new_training':0,'new_simulation':0,
        'new_teacher_queries':0,'new_reset_ids':0,
        'expected_input_sha256':receipt['row']['input_sha256'],
        'expected_legacy_physical_sha256':receipt['row']['physical_sha256'],
        'teacher_query_file':s['query_file'],'teacher_query_sha256':s['query_sha256'],
        'complete_native_state_available_in_archive':False,
        'complete_native_state_reconstruction_qualified':False,
        'formal_contract_frozen':False,'launch_authorized':False,
        'scope':'one already inspected/supervised teacher-path state; post-hoc mechanism preparation, not independent confirmation'}
    for p,h in inputs.items():assert sha(ROOT/p)==h
    with (REPORT/'INPUT_PREPARATION.json').open('x',encoding='utf-8') as f:json.dump(proof,f,indent=2);f.write('\n')
    print(json.dumps({'status':proof['status'],'inputs':len(inputs),'arms':proof['arms'],'prefix':636,'new_simulation':0}))

if __name__=='__main__':prepare()
