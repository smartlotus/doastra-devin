"""Frozen new run, same scientific arms, independent model process lifetimes."""
import copy
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.g2_diagnostic import config as previous
from .analysis import REPORT

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261010_g2_revalidation'
RUN = ROOT / 'runs/g2_revalidation_20261010'
ARMS = previous.ARMS


def source_map():
    result = previous.source_map()
    paths = [p for p in (ROOT / 'research/g2_revalidation').glob('*.py') if p.name != 'monitor.py']
    paths += list((ROOT / 'operations/g2_revalidation').glob('*.ps1'))
    paths += list(ROOT.glob('*G2执行复核*.bat'))
    for path in paths: result[str(path.relative_to(ROOT))] = common.sha256_file(path)
    return result


def prepare():
    if (RUN / 'PIPELINE_STATE.json').exists(): raise ValueError('launched contract cannot change')
    cfg = copy.deepcopy(previous.load()); cfg.pop('digest')
    cfg.update(schema='g2-independent-workers-v1', run=str(RUN), runtime_sources=source_map(),
               revalidation={'reference_run': str(previous.RUN), 'separate_process_per_model': True,
                             'initial_action_tolerance_mm': .1, 'rgb_min_dynamic_range': 2,
                             'golden_actions': common.read_json(REPORT / 'GOLDEN_INITIAL_ACTIONS.json'),
                             'upstream_manifest': common.read_json(REPORT / 'SOURCE_MANIFEST.json'),
                             'budget_per_model_hours': 1., 'automatic_training': False,
                             'scope': 'technical revalidation on reused development resets, not independent confirmation'})
    cfg['digest'] = digest(cfg)
    target = PLAN / 'CONTRACT.json'
    if target.exists() and common.read_json(target) != cfg:
        prior = common.read_json(target)
        common.write_json(PLAN / 'preparation_history' / (prior['digest'] + '.json'), prior)
    common.write_json(target, cfg)
    common.write_json(PLAN / 'READINESS.json', {'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest'],
                      'experiments_started': False, 'new_gpu_rehearsal_performed': False, 'episodes': 240})
    return cfg


def load(): return common.read_json(PLAN / 'CONTRACT.json')


def accepted_sources(cfg):
    accepted=cfg['runtime_sources']
    allowed={'research/g2_revalidation/config.py','research/g2_revalidation/control.py'}
    for path in sorted((RUN/'runtime_revisions').glob('*.json')):
        revision=common.read_json(path)
        if revision['contract_digest']!=cfg['digest'] or revision['old_sources']!=accepted or not revision['user_authorization']:
            raise ValueError('invalid append-only runtime revision')
        if common.sha256_file(revision['verification_file'])!=revision['verification_sha256']:
            raise ValueError('runtime revision verification changed')
        changes={p for p in set(accepted)|set(revision['new_sources']) if accepted.get(p)!=revision['new_sources'].get(p)}
        if not {p.replace('\\','/') for p in changes}<=allowed:raise ValueError('dispatch repair changes scientific/foreign sources')
        accepted=revision['new_sources']
    return accepted


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k != 'digest'}) != cfg['digest']: raise ValueError('contract drift')
    if source_map() != accepted_sources(cfg): raise ValueError('source drift; verified append-only repair required')
    for name, sha in cfg['inputs'].items():
        if common.sha256_file(name) != sha: raise ValueError('policy input drift: ' + name)
    for name, sha in cfg['revalidation']['upstream_manifest'].items():
        if common.sha256_file(ROOT / name) != sha: raise ValueError('upstream receipt drift: ' + name)


def model_cfg(cfg, seed):
    if seed not in cfg['diagnostic']['train_seeds']: raise ValueError('unregistered model seed')
    result = copy.deepcopy(cfg); result.pop('digest')
    result['diagnostic'].update(train_seeds=[seed], episodes=len(ARMS)*cfg['diagnostic']['states'],
                                cap_hours=cfg['revalidation']['budget_per_model_hours'])
    result['digest'] = digest(result)
    return result
