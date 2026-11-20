from pathlib import Path
from copy import deepcopy
import zipfile,hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.baseline_stability.training import load_checkpoint

ROOT=common.ROOT
RUN=ROOT/'runs/local_policy_edit_20261012'
PLAN=ROOT/'plans/20261012_local_policy_edit'
REPORT=ROOT/'reports/local_policy_edit_20261012'


def sources():
    paths=list((ROOT/'research/local_policy_edit').glob('*.py'))
    paths += [ROOT/p for p in ('research/p1_closeout/pipeline.py','research/skill_recovery/common.py',
        'research/skill_recovery/cycle_control.py','research/skill_recovery/teacher_feature_bridge.py',
        'research/skill_recovery/rollout.py','research/banked_rotation/runner.py','research/lane_provenance.py',
        'research/baseline_stability/training.py','research/baseline_stability/control.py',
        'research/perception_lifecycle/probe.py','research/fte_followup/recovery_validation.py',
        'research/angular_supervision/runtime.py','research/p1_closeout/runtime.py','research/followup_suite/resources.py',
        'src/spatial/backend.py','src/spatial/runtime.py')]
    paths += list((ROOT/'operations/local_policy_edit').glob('*.ps1'))
    return {p.relative_to(ROOT).as_posix():common.sha256_file(p) for p in sorted(set(paths))}


def build():
    previous=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    audited=common.read_json(ROOT/'reports/recovery_learning_20261012/N33_RAW_AUDIT.json')
    if audited['status']!='PASS' or common.owner_alive(ROOT/'runs/recovery_learning_20261012'):raise ValueError('released audited recovery assets required')
    cfg={'schema':'local-policy-edit-v1','seeds':[6101,6102],
         'models':[f'{arm}_{seed}' for seed in (6101,6102) for arm in ('base','ungated','gated')],
         'states':deepcopy(previous['states']),'camera_health':deepcopy(previous['camera_health']),
         'prefix_tolerance':previous['prefix_tolerance'],
         'action_stats':previous['action_stats'],'feature_dim':266,'head':{'hidden':256},
         'patch_file':str(REPORT/'PATCH_BANK.npz'),'patch_rule':'whiten with original training std>=1e-3;nearest recovery residual;g=max(0,(d_old-d_new)/(d_old+d_new));old wins ties',
         'episodes':18,'max_forward_attempts':1136,'replay_allowance':200,'training_updates':0,'teacher_action_queries':0,
         'caps_hours':{'evaluation':.5},'hard_time_cap':False,'scope':'known-state method pilot with old-skill retention;no independent confirmation',
         'base':{},'inputs':{},'sources':sources()}
    for seed in cfg['seeds']:
        endpoint=ROOT/f'runs/recovery_learning_20261012/training/control_{seed}'
        saved,p=load_checkpoint(endpoint)
        if p['sha256']!=audited['endpoints'][f'control_{seed}']['sha256']:raise ValueError('audited old-skill source differs')
        cfg['base'][str(seed)]={'run':str(endpoint),'sha256':p['sha256'],'checkpoint':str(endpoint/p['file'])}
        for f in (endpoint/'RESULT.json',endpoint/'CHECKPOINT.json',endpoint/p['file']):cfg['inputs'][str(f)]=common.sha256_file(f)
    # Retain all already pinned input material, without executing or altering the old campaign.
    cfg['inputs'].update(previous['inputs'])
    for f in [ROOT/'plans/20261012_recovery_learning/CONTRACT.json',ROOT/'reports/recovery_learning_20261012/N33_RAW_AUDIT.json',
              ROOT/'runs/recovery_learning_20261012/features/FEATURES.npz',ROOT/'runs/recovery_learning_20261012/features/RESULT.json',
              ROOT/'runs/fte_bridge_20261007/FEATURES_MANIFEST.json',ROOT/'runs/coupled_learning_20261012/features/FEATURES.npz',
              PLAN/'RESEARCH_PLAN.md',REPORT/'PATCH_BANK.npz',REPORT/'PATCH_COMPILE.json']:
        cfg['inputs'][str(f)]=common.sha256_file(f)
    for p in (ROOT/'runs/fte_bridge_20261007/features').glob('*.npz'):cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['digest']=digest(cfg);return cfg


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('local-edit scientific digest drift')
    if sources()!=cfg['sources']:
        state=common.read_json(RUN/'PIPELINE_STATE.json') if (RUN/'PIPELINE_STATE.json').exists() else {}
        if state.get('status')!='COMPLETE' or state.get('contract_digest')!=cfg['digest'] or common.sha256_file(RUN/'RESULT.json')!=state.get('result_sha256'):raise ValueError('live/unfinished local-edit source drift')
        manifest=common.read_json(REPORT/'SOURCE_SNAPSHOT.json');archive=REPORT/'SOURCE_SNAPSHOT.zip'
        if common.sha256_file(archive)!=manifest['archive_sha256']:raise ValueError('completed source archive drift')
        with zipfile.ZipFile(archive) as z:
            for p,h in cfg['sources'].items():
                if hashlib.sha256(z.read(p)).hexdigest()!=h:raise ValueError('completed frozen source drift:'+p)
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('local-edit input drift:'+p)


def load():return common.read_json(PLAN/'CONTRACT.json')


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing run identity retained')
    cfg=build();proof=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('matching native proof required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg);return cfg


def decide(cfg,rows):
    lookup={(r['model'],r['state_id']):bool(r['success']) for r in rows};pairs=[]
    recovery=cfg['states'][:2];retention=cfg['states'][2]
    for seed in cfg['seeds']:
        for state in cfg['states']:
            pairs.append({'seed':seed,'state_id':state['id'],**{a:lookup[(f'{a}_{seed}',state['id'])] for a in ('base','ungated','gated')}})
    improved=all(lookup[(f'gated_{s}',c['id'])] for s in cfg['seeds'] for c in recovery)
    base_failed=all(any(not lookup[(f'base_{s}',c['id'])] for s in cfg['seeds']) for c in recovery)
    retained=all(not lookup[(f'base_{s}',retention['id'])] or lookup[(f'gated_{s}',retention['id'])] for s in cfg['seeds'])
    loss_avoided=any(lookup[(f'base_{s}',retention['id'])] and not lookup[(f'ungated_{s}',retention['id'])] and lookup[(f'gated_{s}',retention['id'])] for s in cfg['seeds'])
    return {'reading':'local_recovery_and_retention_signal' if improved and base_failed and retained else 'local_edit_not_established',
            'both_recoveries_both_seeds':improved,'paired_base_failure_each_recovery':base_failed,'no_old_skill_loss':retained,
            'gate_retention_benefit_observed':loss_avoided,'pairs':pairs,'independent_confirmation':False,'novelty_established':False}
