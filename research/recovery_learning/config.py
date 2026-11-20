from pathlib import Path
from copy import deepcopy
import hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.coupled_learning import config as n30
from research.failure_recovery import config as n32
from research.baseline_stability.training import load_checkpoint
from research.matched_terminal.training import optimizer_steps

ROOT=common.ROOT;PLAN=ROOT/'plans/20261012_recovery_learning';RUN=ROOT/'runs/recovery_learning_20261012'
NATIVE=ROOT/'reports/recovery_learning_20261012/NATIVE_ACCEPTANCE.json'
MANIFEST=ROOT/'reports/failure_recovery_20261012/SUPERVISION_MANIFEST.json'

def sources():
    out=dict(n32.sources())
    for folder in ('research/recovery_learning','operations/recovery_learning'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):out[str(p.relative_to(ROOT))]=common.sha256_file(p)
    for p in ROOT.glob('*N33恢复学习*.bat'):out[p.name]=common.sha256_file(p)
    out['scripts/run.ps1']=common.sha256_file(ROOT/'scripts/run.ps1')
    return out

def build():
    old=n30.load();n30.validate(old);prior=n32.load();n32.validate(prior)
    audit_path=ROOT/'reports/failure_recovery_20261012/N32_RAW_AUDIT.json';audit=common.read_json(audit_path)
    if (common.read_json(n32.RUN/'PIPELINE_STATE.json')['status']!='COMPLETE' or common.owner_alive(n32.RUN)
        or audit['status']!='PASS' or audit['reading']['reading']!='both_losses_reference_recoverable'):
        raise ValueError('audited and released N32 required')
    supervision=common.read_json(MANIFEST)
    if supervision['contexts']!=53 or supervision['executed_lanes']!=313 or supervision['source_audit_sha256']!=common.sha256_file(audit_path):
        raise ValueError('qualified53-context/313-lane source required')
    if sorted(e['contexts'] for e in supervision['episodes'])!=[8,45]:raise ValueError('both recovery trajectories required')
    cfg={k:deepcopy(old[k]) for k in ('seeds','models','feature_dim','head','action_stats','train','camera_health','old_features','angular_features','dense_cache')}
    inputs=dict(prior['inputs'])
    for p in (PLAN/'RESEARCH_PLAN.md',PLAN/'LITERATURE.md',MANIFEST,audit_path,n32.RUN/'RESULT.json'):
        inputs[str(p)]=common.sha256_file(p)
    for sample in supervision['samples']:
        for kind in ('query','receipt'):
            path=Path(sample[kind+'_file']);expected=sample[kind+'_sha256']
            if common.sha256_file(path)!=expected:raise ValueError('recovery source drift')
            inputs[str(path)]=expected
    initial={}
    for seed in old['seeds']:
        path=n30.RUN/'training'/f'candidate_{seed}';saved,pointer=load_checkpoint(path)
        if optimizer_steps(saved['optimizer'])!=3600 or set(saved['sampler_rng'])!={'original','late','angular','coupled'}:
            raise ValueError('N30 matched3600 four-stream source required')
        initial[str(seed)]={'run':str(path),'sha256':pointer['sha256'],'optimizer_steps':3600}
        for p in (path/'CHECKPOINT.json',path/'RESULT.json',path/pointer['file']):inputs[str(p)]=common.sha256_file(p)
    states=[]
    for cell in prior['cells']:
        c=deepcopy(cell);c.update(bank_run=str(n32.RUN/'bank'),bank_key=cell['id'],continuation_steps=400)
        states.append(c)
    retained=deepcopy(old['states'][0]);retained['id']='retention_coupled';states.append(retained)
    for state in states:
        for folder,stage,key in ((state['source_run'],state['source_stage'],state['source_key']),
            (state['bank_run'],'bank',state['bank_key'])):
            stem=hashlib.sha256(key.encode()).hexdigest()
            for suffix in ('.json','.npz'):
                p=Path(folder)/'units'/stage/(stem+suffix);inputs[str(p)]=common.sha256_file(p)
    coupled=str(n30.RUN/'features')
    for folder in (Path(cfg['old_features']),Path(cfg['angular_features']),Path(coupled)):
        for p in (folder/'FEATURES.npz',folder/'RESULT.json'):inputs[str(p)]=common.sha256_file(p)
    cfg['train'].update(updates=200,recovery_rng_offset=400000)
    cfg.update(schema='n33-recovery-learning-v1',run=str(RUN),sources=sources(),inputs=inputs,initial=initial,states=states,
        angular_manifest=str(MANIFEST),coupled_features=coupled,prefix_tolerance=1e-8,
        caps_hours={'features':1/30,'train_each':1/30,'evaluation':1/6},elapsed_time_policy='cumulative_hard_caps',
        episodes=12,training_updates=800,teacher_action_queries=0,new_reset_states=0,automatic_downstream=False,
        scope='two teacher-visitation recovery demonstrations and one old coupled cut; development learning only; no transfer/confirmation/novelty',
        reading_rules={'recovery_local_learning_signal':'both candidates succeed on both new states, at least one paired control fails at each, no old-coupled control-only success',
            'recovery_local_gain_not_established':'any other complete healthy matrix; close this exact200-update mixture'})
    return cfg

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched N33 immutable')
    cfg=build();proof=common.read_json(NATIVE)
    if proof['status']!='PASS' or proof['runtime_sources']!=cfg['sources']:raise ValueError('N33 native acceptance mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE);cfg['digest']=digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
    return cfg
def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N33 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N33 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N33 input drift:'+p)
    if cfg['training_updates']!=800 or cfg['episodes']!=12 or cfg['teacher_action_queries']!=0:raise ValueError('N33 fixed work budget')
def decide(cfg,rows):
    wanted={(s['id'],m) for s in cfg['states'] for m in cfg['models']}
    if len(rows)!=12 or {(r['state_id'],r['model']) for r in rows}!=wanted or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):
        raise ValueError('complete healthy N33 matrix required')
    ok={(r['state_id'],r['model']):bool(r['success']) for r in rows}
    gain=all(all(ok[s['id'],f'candidate_{seed}'] for seed in cfg['seeds']) and
        any(not ok[s['id'],f'control_{seed}'] for seed in cfg['seeds']) for s in cfg['states'][:2])
    loss=any(ok['retention_coupled',f'control_{seed}'] and not ok['retention_coupled',f'candidate_{seed}'] for seed in cfg['seeds'])
    label='recovery_local_learning_signal' if gain and not loss else 'recovery_local_gain_not_established'
    return {'reading':label,'rule':cfg['reading_rules'][label],'successes':{s['id']:{m:ok[s['id'],m] for m in cfg['models']} for s in cfg['states']},'independent_confirmation':False}
