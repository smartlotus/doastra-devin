"""Explicit phase recipes, frozen inputs and late binding of upstream evidence."""
from pathlib import Path
import copy
from research.skill_recovery import common
from research.p1_closeout import contract

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261009_followup_suite'
RUNS={name:ROOT/'runs'/f'{name}_20261009' for name in ('g2_mechanism','g3_weighting','g4_cube_transfer','followup_all')}


def sources():
    result={str(p.relative_to(ROOT)):common.sha256_file(p) for p in (ROOT/'research/followup_suite').glob('*.py')}
    from research.p1_closeout.generative_phase import sources as inherited
    result.update(inherited())
    return result


def recipe():
    return {'schema':'followup-suite-v1','formal_execution_enabled_by_preparation':False,
        'g2':{'base_seed':20274001,'states':20,'seeds':[6101,6102],'rms_mm':2.,
              'structures':['iid','x','y','persistent'],'phases':['all','pre_contact','contact','near_target'],
              'contact':'T_block--Fixed_Jaw contacts at chunk boundary',
              'near_target_m':.04,'episodes':680,'cap_hours_per_seed':6.,
              'gate':'all-phase x-vs-y paired 95% intervals exclude zero in the same direction at both fixed seeds'},
        'g3':{'seeds':[6101,6102],'updates':3000,'batch':64,'weight':2.,'weight_normalization':'coordinate mean=1; ratio=2', 'eval_base':20275001,
              'states':20,'episodes':80,'training_cap_hours':2.,'evaluation_cap_hours':4.,
              'admission':'requires G2 directional gate; otherwise close without training'},
        'g4':{'data_base':889000,'attempts_max':128,'qualified_episodes':28,'train_episodes':24,'validation_episodes':4,
              'seeds':[889501,889502],'dev_base':889701,'states':20,'horizon':6,'updates':3000,
              'effective_batch':64,'microbatch':8,'head_lr':.0003,'beta':.02,
              'task':'native CubePlace; normalized delta XYZ and jaw, jaw never perturbed',
              'student_information':'two RGB cameras/two frames, six joints, own control target/previous action, externally specified goal XYZ',
              'encoder':'shared frozen ImageNet ResNet18 GAP; no inherited PushT task encoder',
              'baseline_gate_each_seed_successes_min':4,'method_admission':'G3 paired intervals positive at both seeds and Cube baseline gate passed',
              'perturb_rms_m':.002,'expert_structures':['baseline','iid','x','y','persistent'],
              'collect_cap_hours':4.,'cache_cap_hours':2.,'train_cap_hours':4.,'eval_cap_hours':3.,
              'expert_cap_hours':3.,'native_dose_relative_tolerance':.1,
              'confirmation_states':40,'confirmation_base':889801,'confirmation_cap_hours':6.},
        'scope':'simulation only; no new novelty claim, no RL or physical robot launch',
        'stop_rule':'registered negative/uncertain/qualification branches retain evidence and stop; no seed or budget expansion'}


def prepare():
    if any((run/'PIPELINE_STATE.json').exists() for run in RUNS.values()):raise ValueError('cannot replace an already launched phase contract')
    from research.p1_closeout import generative_phase as g1
    if (g1.RUN/'PIPELINE_STATE.json').exists():g1.validate(contract.read(g1.CONFIG))
    else:g1.prepare()
    cfg=copy.deepcopy(contract.read(g1.CONFIG))
    cfg.update(schema='remaining-research-contract-v1',phase='G2_G3_G4_PREPARED',suite=recipe(),runtime_sources=sources(),
               phase_runs={k:str(v) for k,v in RUNS.items()},g1_run=str(g1.RUN))
    cfg.pop('digest',None)
    # Freeze only the native Cube environment/expert/specification, not its active learning/operator pipeline.
    snapshot=PLAN/'cube_snapshot'
    original=ROOT/'extensions/manipulation_lab'
    for name in ('__init__.py','env.py','expert.py','specs.py'):
        source=original/'src/manipulation_lab'/name;target=snapshot/'src/manipulation_lab'/name
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
    for source in (original/'assets/so100').rglob('*'):
        if source.is_file():
            target=snapshot/source.relative_to(original);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
    cfg['cube_snapshot']=str(snapshot)
    cfg['cube_inputs']={str(p):common.sha256_file(p) for p in snapshot.rglob('*') if p.is_file()}
    for base in (20274001,20275001,889000,889701,889801):
        contract.seed_audit(base,128 if base==889000 else 100,ignore_paths=(PLAN,*RUNS.values()))
    cube_seed_audit()
    cfg['digest']=contract.digest(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg)
    common.write_json(PLAN/'PREPARATION.json',{'status':'PREPARED_NOT_LAUNCHED','config_digest':cfg['digest'],
        'phase_input_binding':'G2/G3/G4 verify upstream result/checkpoint receipts only when they exist; no invented result',
        'native_cube_snapshot_files':len(cfg['cube_inputs']),'created_utc':common.now_utc(),'experiment_started':False})
    return cfg


def cube_seed_audit():
    import json
    import re
    import subprocess
    roots=[str(p.relative_to(ROOT)) for p in (ROOT/'extensions/manipulation_lab'/name for name in ('runs','configs','reports','.runtime/control')) if p.exists()]
    if not roots:return {'conflicts':[]}
    found=subprocess.run(['rg','-l',r'"[^"\r\n]*seed[^"\r\n]*"\s*:\s*(889\d{3}\b|\[[^\]]*\b889\d{3}\b)',*roots,'--glob','*.json'],cwd=ROOT,capture_output=True,text=True)
    if found.returncode not in (0,1):raise ValueError('native seed audit could not read metadata')
    conflicts=[]
    def visit(value,key,path):
        if isinstance(value,dict):
            for k,v in value.items():visit(v,k,path)
        elif isinstance(value,list):
            for v in value:visit(v,key,path)
        elif isinstance(value,int) and 'seed' in key.lower():
            if 889000<=value<889128 or 889701<=value<889721 or 889801<=value<889841:conflicts.append({'path':path,'field':key,'seed':value})
    for path in found.stdout.splitlines():visit(contract.read(ROOT/path),'',path)
    if conflicts:raise ValueError('native reset intervals already used: '+str(conflicts[:5]))
    return {'conflicts':[],'scope':'native registered seed fields in runs/configs/reports/current control requests'}


def load():return contract.read(PLAN/'CONTRACT.json')


def validate(cfg):
    if contract.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('suite contract drift')
    if sources()!=cfg['runtime_sources']:raise ValueError('suite source drift; do not change active frozen code')
    for p,h in {**cfg['inputs'],**cfg['cube_inputs']}.items():
        if common.sha256_file(p)!=h:raise ValueError('suite input drift: '+p)


def evidence(path):
    path=Path(path)
    if not path.is_file():raise ValueError('WAITING_UPSTREAM: missing '+str(path))
    result=contract.read(path)
    if result.get('status') not in ('COMPLETE','CONDITION_NOT_MET','BASELINE_NOT_QUALIFIED','INDEPENDENT_NOT_CONFIRMED'):
        raise ValueError('upstream receipt is not terminal')
    return {'path':str(path),'sha256':common.sha256_file(path),'result':result}


def bind_upstream(run,paths):
    payload=[{k:v for k,v in evidence(path).items() if k!='result'} for path in paths]
    target=Path(run)/'UPSTREAM_BINDING.json'
    if target.exists() and contract.read(target)!=payload:raise ValueError('upstream evidence drift')
    common.write_json(target,payload)
    return payload


def axis_gate(rows_by_seed):
    from research.fte_followup.recovery_validation import paired_effect
    comparisons={};directions=[]
    for seed,rows in rows_by_seed.items():
        p=paired_effect(rows['all_y'],rows['all_x']);comparisons[str(seed)]=p
        lo,hi=p['paired_bootstrap_95_percent_interval_pp']
        directions.append('y' if lo>0 else 'x' if hi<0 else None)
    admitted=len(directions)==2 and directions[0] is not None and directions[0]==directions[1]
    return {'method_admitted':admitted,'sensitive_axis':directions[0] if admitted else None,'per_seed_x_minus_y':comparisons,
            'boundary':'controlled perturbation sensitivity; not a diagnosis of actual student errors or a permanent method verdict'}


def normalized_weights(axis,dimensions,ratio=2.):
    if axis not in ('x','y') or dimensions<2 or ratio<=0:raise ValueError('invalid sensitive-coordinate weight specification')
    weights=[1.]*dimensions;weights[0 if axis=='x' else 1]=float(ratio)
    mean=sum(weights)/dimensions
    return tuple(value/mean for value in weights)
