"""One frozen recipe and exact local input closure for N8."""
from pathlib import Path
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.p1_closeout import contract as p1

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261011_baseline_stability'
RUN = ROOT / 'runs/baseline_stability_20261011'
POOL_FILES = {
    'F4': ROOT / 'runs/f4_learning_20261010/evaluation/RESETS_MATERIALIZED.json',
    'F3': ROOT / 'runs/ensemble_split_20261010/RESETS_MATERIALIZED.json',
    'P7': ROOT / 'runs/pool_confirmation_20261011/RESETS_MATERIALIZED.json',
}

def source_map():
    result = p1.source_identity()
    folders = ('research/baseline_stability', 'research/diagnostics_20261010', 'research/f4_learning', 'operations/baseline_stability')
    for folder in folders:
        for path in sorted((ROOT / folder).glob('*')):
            if path.suffix in ('.py', '.ps1'): result[path.relative_to(ROOT).as_posix()] = common.sha256_file(path)
    for path in [ROOT / 'research/lane_provenance.py', ROOT/'research/g2_diagnostic/control.py', *ROOT.glob('*N8基线稳定性*.bat')]:
        result[path.relative_to(ROOT).as_posix()] = common.sha256_file(path)
    for folder in ('research/followup_suite',):
        for path in (ROOT / folder).glob('*.py'): result[path.relative_to(ROOT).as_posix()] = common.sha256_file(path)
    return result

def prepare():
    from spatial.runtime import check_runtime
    containment = check_runtime()
    if (RUN / 'PIPELINE_STATE.json').exists(): raise ValueError('launched N8 is immutable')
    inputs = {}
    def pin(path):
        path = Path(path).resolve(); path.relative_to(ROOT) if path.is_relative_to(ROOT) else None
        inputs[str(path)] = common.sha256_file(path)
    cache = ROOT / 'runs/f4_learning_20261010/dense_cache'
    manifest = common.read_json(cache / 'MANIFEST.json'); pin(cache / 'MANIFEST.json')
    for item in manifest['groups'].values():
        path = cache / item['file']
        if common.sha256_file(path) != item['sha256']: raise ValueError('dense cache drift')
        pin(path)
    pools = {}
    for name, path in POOL_FILES.items():
        pin(path); payload = common.read_json(path)
        entries = sorted(payload['resets'], key=lambda e: e['seed'])[:10]
        if len(entries) != 10 or len({e['seed'] for e in entries}) != 10: raise ValueError('pool coverage')
        if any(not e.get('initial_state_sha256') for e in entries): raise ValueError('pool lacks physical hash')
        pools[name] = {'path': str(path), 'selection': 'first ten sorted reset seeds, outcomes ignored', 'resets': entries}
    endpoints = {}
    for seed, run in zip((6101, 6102), p1.FTE_RUNS):
        endpoint = bridge.selected_head_checkpoint(run)
        for file in (endpoint, run/'BRIDGE_CONFIG.json', run/'ACTION_STATS.json'): pin(file)
        endpoints[str(seed)] = {'run': str(run), 'checkpoint': str(endpoint)}
    for name in ('uniform_dense_6101','uniform_dense_6102','execution_aligned_6101','execution_aligned_6102'):
        old=ROOT/'runs/f4_learning_20261010/training'/name
        pointer=common.read_json(old/'CHECKPOINT.json')['current']
        pin(old/'CHECKPOINT.json'); pin(old/pointer['file']); pin(old/'RESULT.json')
    for path in (ROOT/'runs/f4_learning_20261010/RESULT.json', ROOT/'runs/recipe_stability_20261011/RESULT.json',
                 ROOT/'runs/pool_confirmation_20261011/RESULT.json', bridge.PROTOCOL_PATH): pin(path)
    protocol = bridge.load_protocol()
    for name in protocol['teacher']['files']: pin(Path(protocol['teacher']['weights_path']) / name)
    from spatial.core import source_files
    env = source_files(); pin(env['env_source']/'env_gym_ee.py'); pin(env['xml'])
    pin(env['env_source']/'helper.py')
    for path in env['xml'].parent.rglob('*'):
        if path.is_file() and path.suffix.lower() in ('.xml','.stl','.obj','.png'): pin(path)
    for path in (env['dataset']/'meta').rglob('*'):
        if path.is_file() and path.suffix.lower() in ('.json','.jsonl','.parquet'): pin(path)
    cfg = {'schema':'n8-baseline-stability-v1', 'run':str(RUN), 'sources':source_map(), 'inputs':inputs,
           'dense_cache':str(cache), 'feature_dim':manifest['feature_dim'], 'pools':pools, 'endpoints':endpoints,
           'action_stats':str(p1.FTE_RUNS[0]/'ACTION_STATS.json'), 'seeds':[6101,6102],
           'head':{'hidden':256}, 'train':{'updates':3000,'batch':64,'lr':0.0003,'weight_decay':0.01,
           'beta':0.02,'checkpoint_every':100,'precision':'float32','selection':'fixed endpoint',
           'rng':'seed Python, NumPy, Torch, CUDA BEFORE head construction; sampler seed=seed'},
           'caps_hours':{'audit':0.25,'train_each':0.5,'evaluation':2.0}, 'episodes':120,
           'models':['seeded_6101','seeded_6102','old_6101','old_6102'],
           'max_steps':1000,'mode':'h6','new_states':0,'teacher_action_queries':0,
           'reading_rules':{'baseline_calibrated':'both seeded heads reach at least 2/10 in EVERY retained pool; eligibility signal only',
                            'baseline_not_calibrated':'any seeded head falls below 2/10 in any pool; close this calibration recipe',
                            'technical_failure':'missing/invalid/identity-inconsistent evidence; no scientific reading'},
           'scope':'reused development pools; seeded baseline calibration, not a new method, independent confirmation, or novelty',
           'automatic_downstream':False}
    cfg['digest']=p1.digest(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg)
    common.write_json(PLAN/'READINESS.json',{'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest'],'episodes':120,'run_created':False,'containment':containment})
    return cfg

def load(): return common.read_json(PLAN/'CONTRACT.json')

def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']: raise ValueError('N8 contract drift')
    if source_map()!=cfg['sources']: raise ValueError('N8 sources changed; preserve old run and prepare a new version')
    for path,sha in cfg['inputs'].items():
        if common.sha256_file(path)!=sha: raise ValueError('N8 input drift: '+path)

def decide(cfg, summary):
    expected={(m,p) for m in cfg['models'] for p in cfg['pools']}
    if set(summary)!= {f'{m}|{p}' for m,p in expected}: raise ValueError('incomplete model/pool matrix')
    for value in summary.values():
        if value['count']!=10 or value['invalid']!=0: raise ValueError('technical qualification failed')
    okay=all(summary[f'seeded_{s}|{p}']['successes']>=2 for s in cfg['seeds'] for p in cfg['pools'])
    label='baseline_calibrated' if okay else 'baseline_not_calibrated'
    return {'reading':label,'rule':cfg['reading_rules'][label],'automatic_downstream':False}
