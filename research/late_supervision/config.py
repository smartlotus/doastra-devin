from pathlib import Path
import subprocess
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.baseline_stability import config as n8
from research.late_reachability import config as n14
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_late_supervision';RUN=ROOT/'runs/late_supervision_20261011'

def sources():
    result=n14.sources()
    for folder in ('research/late_supervision','operations/late_supervision'):
        for path in (ROOT/folder).glob('*'):
            if path.suffix in ('.py','.ps1'):result[path.relative_to(ROOT).as_posix()]=common.sha256_file(path)
    for p in ROOT.glob('*N15晚期监督*.bat'):result[p.name]=common.sha256_file(p)
    return result

def seed_inventory(low,high):
    paths=subprocess.check_output(['rg','--files','runs','plans','-g','*RESETS*.json','-g','*CONTRACT*.json'],cwd=ROOT,text=True).splitlines()
    pins={};seeds=set();intervals=[]
    def walk(value):
        if isinstance(value,list):
            for x in value:walk(x)
        elif isinstance(value,dict):
            for key,x in value.items():
                if key in ('seed','reset_seed') and isinstance(x,int) and x>=1000000:seeds.add(x)
                if key in ('base_seed','seed_base','reset_base','dev_base','base') and isinstance(x,int) and x>=1000000:
                    length=max(int(value.get('count',0)),int(value.get('max_probe',0)),2000)
                    intervals.append([x,x+length])
                walk(x)
    for name in paths:
        path=ROOT/name
        if path.is_relative_to(PLAN) or path.is_relative_to(RUN):continue
        payload=common.read_json(path);walk(payload);pins[str(path)]=common.sha256_file(path)
    if any(low<=s<=high for s in seeds) or any(a<=high and b>=low for a,b in intervals):raise ValueError('N15 evaluation interval previously registered')
    return {'status':'DISJOINT_REGISTERED_INTERVAL','low':low,'high':high,'manifests':pins,'explicit_reset_seeds':sorted(seeds),'conservative_base_intervals':intervals,
        'scope':'all root runs/plans reset manifests and contracts; excludes manipulation_lab branch; unrecorded history cannot be inferred'}

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N15 launched identity is immutable')
    base=n14.load();n14.validate(base);result=common.read_json(n14.RUN/'RESULT.json')
    if result['reading']['reading']!='late_reference_signal':raise ValueError('N15 requires registered late reference signal')
    chosen=sorted([r for r in result['rows'] if r['arm']=='teacher' and r['success']],key=lambda r:r['reset_seed'])
    if [r['reset_seed'] for r in chosen]!=[20287007,20287008]:raise ValueError('N15 selection differs from fixed two recovered cases')
    ordinary=n8.load();inputs=dict(base['inputs']);selection=[]
    for row in chosen:
        entry=next(e for e in base['selection'] if e['seed']==row['reset_seed'])
        selection.append({**entry,'late_state_sha256':row['late_state_sha256'],'late_camera_sha256':row['late_camera_sha256']})
    low=20292001;high=20292100;inventory=seed_inventory(low,high)
    PLAN.mkdir(parents=True,exist_ok=True);common.write_json(PLAN/'SEED_INVENTORY.json',inventory)
    inputs.update(inventory['manifests'])
    for p in (PLAN/'SEED_INVENTORY.json',PLAN/'RESEARCH_PLAN.md',n14.RUN/'RESULT.json'):
        inputs[str(p)]=common.sha256_file(p)
    initial={}
    for seed in (6101,6102):
        child=n8.RUN/'training'/f'seeded_{seed}';pointer=common.read_json(child/'CHECKPOINT.json')['current']
        initial[str(seed)]={'run':str(child),'sha256':pointer['sha256'],'step':3000}
        for p in (child/'CHECKPOINT.json',child/pointer['file'],child/'RESULT.json'):
            inputs[str(p)]=common.sha256_file(p)
    cfg={'schema':'n15-qualified-late-supervision-v1','run':str(RUN),'sources':sources(),'inputs':inputs,'selection':selection,
        'dense_cache':ordinary['dense_cache'],'feature_dim':ordinary['feature_dim'],'head':ordinary['head'],'action_stats':ordinary['action_stats'],
        'initial':initial,'seeds':[6101,6102],'models':['control_6101','candidate_6101','control_6102','candidate_6102'],
        'prefix_steps':600,'max_steps':1000,'max_teacher_calls':154,'planned_max_calls':134,'replay_allowance':20,'minimum_eligible_labels':20,
        'caps_hours':{'collect':1/3,'features':1/6,'pool':1/12,'train_each':.25,'evaluation':1.},
        'camera_health':base['camera_health'],'prefix_tolerance':1e-8,'pool':{'low':low,'high':high,'count':20},'episodes':80,
        'train':{**ordinary['train'],'updates':1000,'total_contexts':384,'candidate_late_contexts':192,'late_rng_offset':100000,'optimizer':'clone matched original AdamW moments'},
        'gate':{'minimum_control_successes':4,'bootstrap_seed':7301},
        'reading_rules':{'baseline_unqualified':'any continued ordinary control below4/20; no clean data effect attribution',
          'development_late_supervision_signal':'both candidate-minus-control paired bootstrap lower bounds exceed zero; warrants separate confirmation, not novelty',
          'no_late_supervision_signal':'qualified controls but either paired lower bound does not exceed zero; close exact mixture/update version'},
        'scope':'post-hoc selected qualified teacher recovery data, matched continuation, fresh development resets; not confirmation or novelty',
        'automatic_downstream':False}
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N15 contract drift')
    accepted=cfg['sources']
    for path in sorted((Path(cfg['run'])/'contract_runtime_revisions').glob('*.json')):
        revision=common.read_json(path)
        if revision['contract_digest']!=cfg['digest'] or revision['old_sources']!=accepted or revision['budget_changed'] or revision['scientific_inputs_changed']:
            raise ValueError('N15 invalid runtime-only revision')
        changed={k for k in set(accepted)|set(revision['new_sources']) if accepted.get(k)!=revision['new_sources'].get(k)}
        if any(not k.startswith(('research/late_supervision/','operations/late_supervision/')) for k in changed):raise ValueError('N15 repair cannot hot-change frozen prior stages')
        ticket=Path(revision['verification_file'])
        if not revision['user_authorization'] or common.sha256_file(ticket)!=revision['verification_sha256'] or common.read_json(ticket)['status']!='PASS':raise ValueError('N15 repair lacks verified authorization/evidence')
        accepted=revision['new_sources']
    if sources()!=accepted:raise ValueError('N15 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N15 input drift: '+p)

def decide(cfg,summary,effects):
    count=cfg.get('pool',{}).get('count',20)
    if set(summary)!=set(cfg['models']) or any(v['count']!=count or v['invalid'] for v in summary.values()):raise ValueError('N15 complete valid matrix required')
    if any(summary[f'control_{s}']['successes']<cfg['gate']['minimum_control_successes'] for s in cfg['seeds']):label='baseline_unqualified'
    elif all(effects[str(s)]['paired_bootstrap_95_percent_interval_pp'][0]>0 for s in cfg['seeds']):label='development_late_supervision_signal'
    else:label='no_late_supervision_signal'
    return {'reading':label,'rule':cfg['reading_rules'][label]}
