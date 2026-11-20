from pathlib import Path
from copy import deepcopy
import hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.banked_rotation import config as n26
from research.matched_terminal import config as n23

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261012_angular_supervision'
RUN = ROOT / 'runs/angular_supervision_20261012'
NATIVE = ROOT / 'reports/angular_supervision_20261012/NATIVE_ACCEPTANCE.json'


def sources():
    out = dict(n26.sources())
    for folder in ('research/angular_supervision', 'operations/angular_supervision'):
        for p in (ROOT / folder).glob('*'):
            if p.suffix in ('.py', '.ps1'):
                out[str(p.relative_to(ROOT))] = common.sha256_file(p)
    for p in ROOT.glob('*N27旋转监督*.bat'):
        out[p.name] = common.sha256_file(p)
    return out


def pin(inputs, path):
    p = Path(path)
    inputs[str(p)] = common.sha256_file(p)


def build():
    prior = n26.load()
    n26.validate(prior)
    old = n23.load()
    n23.validate(old)
    support_path = ROOT / 'reports/banked_rotation_20261012/authorized_completion/ANGULAR_LEARNING_SUPPORT.json'
    support = common.read_json(support_path)
    audit = common.read_json(support_path.parent / 'N26_RAW_AUDIT.json')
    if support['status'] != 'QUALIFIED_ALL_COMPLETE_RECOVERIES' or support['contexts'] != 104 or support['executed_lanes'] != 616 or not audit['matrix_complete']:
        raise ValueError('fixed angular source unqualified')
    inputs = dict(prior['inputs'])
    if support['source_audit_sha256'] != common.sha256_file(support_path.parent / 'N26_RAW_AUDIT.json'):
        raise ValueError('full source audit changed')
    for p in (support_path, support_path.parent / 'N26_RAW_AUDIT.json', PLAN / 'RESEARCH_PLAN_V2.md', ROOT/'docs/RUNTIME_TIME_POLICY_20261012.md'):
        pin(inputs, p)
    for item in support['samples']:
        for field, sha in (('query_file', 'query_sha256'), ('receipt_file', 'receipt_sha256')):
            if common.sha256_file(item[field]) != item[sha]:
                raise ValueError('angular sample changed')
            pin(inputs, item[field])
    angular = []
    for entry in support['selection']:
        cell = deepcopy(entry)
        cell.update(id=f"angular_{entry['optimizer_seed']}",bank_run=str(n26.RUN/'bank'),bank_key=entry['id'])
        angular.append(cell)
    entry = deepcopy(old['selection'][0])
    retention = dict(entry, id='retention', source_stage='relabel', cut_step=600,
        bank_run=str(ROOT / '.runtime/n26_native_20261012/bank'), bank_key='old20287007|late')
    states = [*angular, retention]
    for cell in states:
        stem = hashlib.sha256(cell['bank_key'].encode()).hexdigest()
        for ext in ('.json', '.npz'):
            pin(inputs, Path(cell['bank_run']) / 'units/bank' / (stem + ext))
        pin(inputs, Path(cell['bank_run']) / 'RESULT.json')
        stem = hashlib.sha256(cell['source_key'].encode()).hexdigest()
        for ext in ('.json', '.npz'):
            pin(inputs, Path(cell['source_run']) / 'units' / cell['source_stage'] / (stem + ext))
    initial = {}
    for seed in old['seeds']:
        path = n23.RUN / 'training' / f'candidate_{seed}'
        pointer = common.read_json(path / 'CHECKPOINT.json')['current']
        initial[str(seed)] = {'run': str(path), 'sha256': pointer['sha256'], 'optimizer_steps': 3200}
        for p in (path / 'CHECKPOINT.json', path / 'RESULT.json', path / pointer['file']):
            pin(inputs, p)
    old_features = n23.RUN / 'features'
    for p in (old_features / 'FEATURES.npz', old_features / 'RESULT.json'):
        pin(inputs, p)
    train = deepcopy(old['train'])
    train.update(updates=200, angular_contexts=96, angular_rng_offset=200000)
    return dict(schema='n27-angular-supervision-v2', run=str(RUN), sources=sources(), inputs=inputs,
        seeds=[6101, 6102], models=['control_6101', 'candidate_6101', 'candidate_6102', 'control_6102'],
        initial=initial, states=states, angular_manifest=str(support_path), old_features=str(old_features),
        dense_cache=old['dense_cache'], feature_dim=old['feature_dim'], head=old['head'],
        action_stats=old['action_stats'], train=train, camera_health=old['camera_health'], prefix_tolerance=1e-8,
        caps_hours={'features':1/30, 'train_each':1/30, 'evaluation':.1},
        elapsed_time_policy='advisory',time_policy_authority='direct user instruction2026-10-12, pinned RUNTIME_TIME_POLICY_20261012.md',
        episodes=12, continuation_steps=400, training_updates=800, teacher_action_queries=0, new_reset_states=0,
        automatic_downstream=False,
        reading_rules={'angular_local_learning_signal':'both candidate seeds succeed on both angular states, at least one angular control fails, no control-only retention success',
            'angular_local_gain_not_established':'any other complete healthy matrix; close exact mixture/update recipe without extra sampling'},
        scope='three previously used known states, two complete angular supervision trajectories, matched200 updates per arm/seed; no generalization, confirmation, yaw-only cause or novelty')


def prepare():
    if (RUN / 'PIPELINE_STATE.json').exists():
        raise ValueError('launched N27 identity immutable')
    cfg = build()
    proof = common.read_json(NATIVE)
    if proof['status'] != 'PASS' or proof['runtime_sources'] != cfg['sources']:
        raise ValueError('N27 native acceptance mismatch')
    pin(cfg['inputs'], NATIVE)
    cfg['digest'] = digest(cfg)
    common.write_json(PLAN / 'CONTRACT.json', cfg)
    return cfg


def load():
    return common.read_json(PLAN / 'CONTRACT.json')


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'}) != cfg['digest']:
        raise ValueError('N27 scientific contract drift')
    accepted = cfg['sources']
    for path in sorted((RUN / 'contract_runtime_revisions').glob('*.json')):
        rev = common.read_json(path)
        if rev['old_sources'] != accepted or rev['contract_digest'] != cfg['digest'] or not rev['user_authorization']:
            raise ValueError('invalid N27 operational revision chain')
        changes = {k for k in set(accepted)|set(rev['new_sources']) if accepted.get(k)!=rev['new_sources'].get(k)}
        allowed = {'research/angular_supervision/control.py', 'research/angular_supervision/monitor.py'}
        if not changes or not {k.replace('\\','/') for k in changes} <= allowed or rev['budget_changed'] or rev['scientific_inputs_changed']:
            raise ValueError('revision changes scientific source, budget or inputs')
        if common.sha256_file(rev['verification_file']) != rev['verification_sha256']:
            raise ValueError('revision verification changed')
        accepted = rev['new_sources']
    if sources() != accepted:
        raise ValueError('N27 runtime source drift')
    for p, sha in cfg['inputs'].items():
        if common.sha256_file(p) != sha:
            raise ValueError('N27 input drift: ' + p)


def admit_operational_repair(*,verification_file,user_authorization):
    if common.owner_alive(RUN) or any(common.owner_alive(p) for p in [RUN/'features',RUN/'evaluation',*[RUN/'training'/m for m in load()['models']]]):
        raise ValueError('live N27 writer; no operational revision admitted')
    cfg=load();accepted=cfg['sources']
    revisions=sorted((RUN/'contract_runtime_revisions').glob('*.json'))
    for path in revisions:accepted=common.read_json(path)['new_sources']
    current=sources();changes={k for k in set(accepted)|set(current) if accepted.get(k)!=current.get(k)}
    if not changes or not {k.replace('\\','/') for k in changes}<={'research/angular_supervision/control.py','research/angular_supervision/monitor.py'}:
        raise ValueError('only operational control/monitor source repair is allowed')
    proof=common.read_json(verification_file)
    if not user_authorization or proof['status']!='PASS' or proof['old_sources']!=accepted or proof['new_sources']!=current:
        raise ValueError('matching verified repair evidence and authorization required')
    rev={'contract_digest':cfg['digest'],'old_sources':accepted,'new_sources':current,'verification_file':str(Path(verification_file).resolve()),
        'verification_sha256':common.sha256_file(verification_file),'user_authorization':user_authorization,
        'budget_changed':False,'scientific_inputs_changed':False,'created_utc':common.now_utc()}
    target=RUN/'contract_runtime_revisions'/f'{len(revisions)+1:03d}.json'
    if target.exists():raise ValueError('revision already exists')
    common.write_json(target,rev);validate(cfg)
    return target


def decide(cfg, rows):
    wanted = {(s['id'], m) for s in cfg['states'] for m in cfg['models']}
    if len(rows) != len(wanted) or {(r['state_id'],r['model']) for r in rows} != wanted or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):
        raise ValueError('complete healthy N27 matrix required')
    success = {(r['state_id'],r['model']):bool(r['success']) for r in rows}
    angular = [s['id'] for s in cfg['states'] if s['id'].startswith('angular_')]
    angular_candidates = all(success[state,f'candidate_{s}'] for state in angular for s in cfg['seeds'])
    angular_control_failure = any(not success[state,f'control_{s}'] for state in angular for s in cfg['seeds'])
    retention_loss = any(success['retention',f'control_{s}'] and not success['retention',f'candidate_{s}'] for s in cfg['seeds'])
    label = 'angular_local_learning_signal' if angular_candidates and angular_control_failure and not retention_loss else 'angular_local_gain_not_established'
    return {'reading':label, 'rule':cfg['reading_rules'][label], 'successes':{s['id']:{m:success[s['id'],m] for m in cfg['models']} for s in cfg['states']}}
