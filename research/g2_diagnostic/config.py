"""Separate diagnostic identity; preparation grants no run authorization."""
from pathlib import Path
import copy
from research.skill_recovery import common
from research.p1_closeout import contract
from .analysis import SOURCE, REPORT, load_source

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261009_g2_diagnostic'
RUN = ROOT / 'runs/g2_diagnostic_20261009'
ARMS = ('baseline_before', 'noise_a', 'anti_a', 'noise_b', 'anti_b', 'baseline_after')


def source_map():
    from research.followup_suite.config import sources
    paths = list(sources())
    paths += [str(p.relative_to(ROOT)) for p in (ROOT / 'research/g2_diagnostic').glob('*.py')]
    paths += [str(p.relative_to(ROOT)) for p in (ROOT / 'operations/g2_diagnostic').glob('*.ps1')]
    paths += [str(p.relative_to(ROOT)) for p in ROOT.glob('*G2复现诊断*.bat')]
    return {p: common.sha256_file(ROOT / p) for p in sorted(set(paths))}


def prepare():
    if (RUN / 'PIPELINE_STATE.json').exists() or common.owner_alive(RUN):
        raise ValueError('cannot replace a launched diagnostic contract')
    records, manifest = load_source()
    analysis = common.read_json(REPORT / 'ANALYSIS.json')
    if contract.digest(manifest) != analysis['source_manifest_digest']:
        raise ValueError('offline report/source identity mismatch')
    # Retain verified policy dependencies; Cube transfer is outside this diagnostic scope.
    cfg = copy.deepcopy(contract.read(ROOT / 'plans/20261009_followup_suite/CONTRACT.json'))
    for name in ('digest', 'suite', 'phase_runs', 'cube_snapshot', 'cube_inputs', 'g1'):
        cfg.pop(name, None)
    resets = common.read_json(SOURCE / 'seed_6101/RESETS_MATERIALIZED.json')
    cfg.update(schema='g2-replay-diagnostic-v1', phase='DIAGNOSTIC_ONLY', run=str(RUN),
               runtime_sources=source_map(), diagnostic={
                   'train_seeds': [6101, 6102], 'arms': list(ARMS), 'states': 20,
                   'episodes': 240, 'cap_hours': 2., 'rms_mm': 2.,
                   'noise_streams': {'a': 91001, 'b': 91002},
                   'phase': 'before first sampled T_block--Fixed_Jaw contact; never called physical approach-only',
                   'noise_index': 'SeedSequence(stream,reset_seed), draw at every replan including unexposed blocks',
                   'reset_payload': resets, 'source_manifest_digest': contract.digest(manifest),
                   'posthoc_development_diagnostic': True, 'fresh_confirmation': False,
                   'new_trainings': 0, 'automatic_downstream': False,
                   'decision': 'report baseline agreement and all four draw/sign effects per fixed model; no training admission',
                   'pause': 'at next replan boundary; committed units skip; unfinished episode replays with same seeds'})
    cfg['diagnostic']['registered_initial_hashes'] = {
        str(k): v[0]['initial_state_sha256'] for k, v in records[6101]['baseline'].items()}
    cfg['digest'] = contract.digest(cfg)
    path = PLAN / 'CONTRACT.json'
    if path.exists() and contract.read(path) != cfg:
        previous = contract.read(path)
        common.write_json(PLAN / 'preparation_history' / (previous['digest'] + '.json'), previous)
    common.write_json(path, cfg)
    common.write_json(PLAN / 'READINESS.json', {
        'status': 'PREPARED_NOT_LAUNCHED', 'config_digest': cfg['digest'],
        'verified_source_episodes': 680, 'planned_episodes': 240, 'formal_execution': False,
        'gpu_rollout_tested': False, 'source_run': str(SOURCE), 'run': str(RUN)})
    return cfg


def load():
    return contract.read(PLAN / 'CONTRACT.json')


def validate(cfg, *, inputs=True):
    if contract.digest({k: v for k, v in cfg.items() if k != 'digest'}) != cfg['digest']:
        raise ValueError('diagnostic contract digest mismatch')
    if cfg['run'] != str(RUN) or cfg['diagnostic']['arms'] != list(ARMS):
        raise ValueError('unregistered diagnostic run/arms')
    if source_map() != cfg['runtime_sources']:
        raise ValueError('diagnostic source drift; no hash overwrite on resume')
    if inputs:
        for p, expected in cfg['inputs'].items():
            if common.sha256_file(p) != expected:
                raise ValueError('policy input drift: ' + p)
        manifest = common.read_json(REPORT / 'SOURCE_MANIFEST.json')
        if contract.digest(manifest) != cfg['diagnostic']['source_manifest_digest']:
            raise ValueError('upstream manifest changed')
        for p, expected in manifest.items():
            if common.sha256_file(ROOT / p) != expected:
                raise ValueError('upstream G2 evidence changed: ' + p)
