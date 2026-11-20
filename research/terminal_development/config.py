from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import contract
from research.matched_terminal import config as prior
from research.matched_terminal.training import optimizer_steps
from research.baseline_stability.training import load_checkpoint

ROOT=common.ROOT;PLAN=ROOT/'plans/20261012_terminal_development';RUN=ROOT/'runs/terminal_development_20261012'
NATIVE=ROOT/'reports/terminal_development_20261012/NATIVE_ACCEPTANCE.json'
LOW,HIGH=20292001,20292100

def sources():
    out=dict(prior.sources())
    for folder in ('research/terminal_development','operations/terminal_development'):
        for path in (ROOT/folder).glob('*'):
            if path.suffix in ('.py','.ps1'):out[str(path.relative_to(ROOT))]=common.sha256_file(path)
    for p in ROOT.glob('*N24未见初态评测*.bat'):out[p.name]=common.sha256_file(p)
    return out

def freshness():
    inventory_path=ROOT/'plans/20261011_late_supervision/SEED_INVENTORY.json'
    inventory=common.read_json(inventory_path);pins={str(inventory_path):common.sha256_file(inventory_path)}
    if inventory['low']!=LOW or inventory['high']!=HIGH or inventory['status']!='DISJOINT_REGISTERED_INTERVAL':raise ValueError('N15 inventory differs')
    for name,sha in inventory['manifests'].items():
        if common.sha256_file(name)!=sha:raise ValueError('pre-N15 interval inventory changed: '+name)
        pins[name]=sha
    n15=ROOT/'runs/late_supervision_20261011';state=common.read_json(n15/'PIPELINE_STATE.json')
    if state['status']!='DATA_UNQUALIFIED' or set(state['stages'])!={'collection'} or (n15/'pool').exists() or (n15/'evaluation').exists():
        raise ValueError('N15 interval may have been consumed')
    pins[str(n15/'PIPELINE_STATE.json')]=common.sha256_file(n15/'PIPELINE_STATE.json')
    # Named subsequent mainline contracts and their raw episode receipts, not arbitrary historical logs.
    folders=('20261011_teacher_stability','20261011_renderer_context','20261011_known_endgame_learning',
        '20261011_contact_path','20261011_masked_terminal','20261012_masked_terminal_repair',
        '20261012_terminal_execution_diagnostic','20261012_fixed_cadence_tail','20261012_matched_terminal_repair')
    inspected=[]
    def check(value):
        if isinstance(value,list):
            for child in value:check(child)
        elif isinstance(value,dict):
            for key,child in value.items():
                if key in ('seed','reset_seed') and isinstance(child,int) and LOW<=child<=HIGH:raise ValueError('later mainline consumes interval')
                check(child)
    for folder in folders:
        p=ROOT/'plans'/folder/'CONTRACT.json'
        cfg=common.read_json(p);check(cfg);pins[str(p)]=common.sha256_file(p)
        run=Path(cfg['run']);files=[run/'RESULT.json',*run.glob('**/units/*/*.json')]
        for f in files:
            if not f.exists():continue
            check(common.read_json(f));pins[str(f)]=common.sha256_file(f)
        inspected.append(str(run))
    return {'status':'UNEXECUTED_RESERVED_DEVELOPMENT_INTERVAL','low':LOW,'high':HIGH,'pins':pins,
        'later_runs_checked':inspected,'scope':'N15 pre-registration inventory plus named subsequent mainline contracts/commits; unrecorded executions cannot be inferred'}

def build():
    parent=prior.load();prior.validate(parent)
    audit_path=ROOT/'reports/matched_terminal_20261012/N23_RAW_AUDIT.json';audit=common.read_json(audit_path)
    if audit['status']!='PASS' or audit['reading']['reading']!='matched_terminal_local_signal':raise ValueError('N24 requires audited N23 local signal')
    fresh=freshness();cfg={k:parent[k] for k in ('models','seeds','feature_dim','head','action_stats','train','camera_health')}
    inputs=dict(parent['inputs']);inputs.update(fresh['pins']);inputs[str(audit_path)]=common.sha256_file(audit_path)
    endpoints={}
    for model in cfg['models']:
        path=Path(parent['retained_controls'][model]['run']) if model.startswith('control_') else prior.RUN/'training'/model
        payload,pointer=load_checkpoint(path)
        if payload['step']!=200 or optimizer_steps(payload['optimizer'])!=3200:raise ValueError('N24 fixed optimizer history differs')
        endpoints[model]={'run':str(path),'endpoint_sha256':pointer['sha256'],'optimizer_steps':3200}
        for p in (path/'RESULT.json',path/'CHECKPOINT.json',path/pointer['file']):inputs[str(p)]=common.sha256_file(p)
    inputs[str(PLAN/'RESEARCH_PLAN.md')]=common.sha256_file(PLAN/'RESEARCH_PLAN.md')
    cfg.update(schema='n24-terminal-development-v1',run=str(RUN),sources=sources(),inputs=inputs,endpoints=endpoints,
        freshness=fresh,pool={'low':LOW,'high':HIGH,'count':20},max_steps=1000,episodes=80,
        caps_hours={'pool':1/30,'evaluation':1/3},gate={'minimum_control_successes':4,'bootstrap_seed':7301},
        reading_rules={'baseline_unqualified':'at least one retained control below4/20; no clean learning attribution; preserve results and close fixed version',
            'development_terminal_transfer_signal':'both seed-specific candidate-minus-control paired bootstrap95% lower bounds strictly exceed zero with qualified controls',
            'no_terminal_transfer_signal':'qualified controls but at least one seed-specific paired lower bound does not exceed zero; close fixed data/target recipe'},
        teacher_action_queries=0,training_updates=0,new_training_states=0,automatic_downstream=False,
        scope='twenty newly materialized full home development resets; fixed matched endpoints; no confirmation or novelty')
    return cfg

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N24 launched run immutable')
    cfg=build();native=common.read_json(NATIVE)
    if native['status']!='PASS' or native['runtime_sources']!=cfg['sources']:raise ValueError('N24 native acceptance mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE);cfg['digest']=contract.digest(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')

def validate(cfg):
    if contract.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N24 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N24 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N24 input drift: '+p)

def decide(cfg,summary,effects):
    if set(summary)!=set(cfg['models']) or any(r['count']!=cfg['pool']['count'] or r['invalid'] for r in summary.values()):raise ValueError('complete valid N24 matrix required')
    if any(summary[f'control_{s}']['successes']<cfg['gate']['minimum_control_successes'] for s in cfg['seeds']):label='baseline_unqualified'
    elif all(effects[str(s)]['paired_bootstrap_95_percent_interval_pp'][0]>0 for s in cfg['seeds']):label='development_terminal_transfer_signal'
    else:label='no_terminal_transfer_signal'
    return {'reading':label,'rule':cfg['reading_rules'][label]}
