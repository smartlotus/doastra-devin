from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.matched_execution_loss import config as n11
from research.teacher_reachability import config as n12

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261011_in_situ_relabel'
RUN = ROOT / 'runs/in_situ_relabel_20261011_r4'

def sources():
    out = {}
    for folder in ('research/in_situ_relabel', 'operations/in_situ_relabel'):
        for p in (ROOT / folder).glob('*'):
            if p.suffix in ('.py', '.ps1'): out[p.relative_to(ROOT).as_posix()] = common.sha256_file(p)
    return out

def prepare():
    if (RUN / 'PIPELINE_STATE.json').exists(): raise ValueError('N13 already launched')
    n12cfg = n12.load(); n12.validate(n12cfg)
    result = common.read_json(n12.RUN / 'RESULT.json')
    if result['reading']['reading'] != 'teacher_reachability_signal': raise ValueError('N13 requires N12 reachability signal')
    sel = common.read_json(PLAN / 'SELECTION.json')
    if [x['reset']['seed'] for x in n12cfg['selection']] != [x['reset_seed'] for x in sel['selected']]: raise ValueError('N13 selection drift')
    base = n11.load(); n11.validate(base)
    endpoint = base['controls']['control_6101']
    candidate_run = n11.RUN / 'training/candidate_6101'
    candidate_result = common.read_json(candidate_run / 'RESULT.json')
    candidate_sha = candidate_result['endpoint_sha256']
    inputs = {str(n12.RUN / 'RESULT.json'): common.sha256_file(n12.RUN / 'RESULT.json'),
              str(n12.PLAN / 'CONTRACT.json'): common.sha256_file(n12.PLAN / 'CONTRACT.json'),
              str(n11.PLAN / 'CONTRACT.json'): common.sha256_file(n11.PLAN / 'CONTRACT.json'),
              str(candidate_run / 'RESULT.json'): common.sha256_file(candidate_run / 'RESULT.json')}
    cfg = {'schema':'n13-in-situ-relabel-v1','run':str(RUN),'sources':sources(),'inputs':inputs,
           'selection':sel['selected'],'student_model':'candidate_6101','student_run':str(candidate_run),
           'student_endpoint_sha256':candidate_sha,'student_endpoint_note':'N11 candidate 6101 fixed endpoint; no retraining',
           'teacher':'unchanged DDPM100 raw[1:7] serving','mode':'h6','max_steps':1000,
           'episodes':6,'queries_per_episode':6,'query_cap':36,'phase_caps':{'approach':12,'rotation_completion':12,'endgame':12},
           'cap_hours':0.5,'camera_health':n12cfg['camera_health'],'teacher_action_queries':36,'training_updates':0,'new_states':0,
           'reading_rules':{'qualified_labels':'all six episodes valid and at least one valid label in each targeted phase; prepare a separate training contract',
                            'coverage_mixed':'technical validity passes but a targeted phase has no valid label; collect no more data automatically',
                            'technical_failure':'camera, identity, provenance, pause or budget failure is not a behavior result'},
           'scope':'in-situ labels on six reused student-failure reset seeds; diagnostic only, not a learning or novelty claim',
           'automatic_downstream':False}
    cfg['digest'] = p1.digest(cfg)
    PLAN.mkdir(parents=True, exist_ok=True)
    common.write_json(PLAN/'CONTRACT.json', cfg)
    common.write_json(PLAN/'READINESS.json', {'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest'],'episodes':6,'query_cap':36})
    return cfg

def load(): return common.read_json(PLAN/'CONTRACT.json')

def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k != 'digest'}) != cfg['digest']: raise ValueError('N13 contract drift')
    expected = cfg['sources']
    for path in sorted((Path(cfg['run'])/'runtime_revisions').glob('*.json')):
        revision = common.read_json(path)
        if revision['contract_digest'] != cfg['digest'] or revision['original_sources'] != expected:
            raise ValueError('N13 revision chain mismatch')
        if revision['scientific_inputs_changed'] or revision['budget_changed']:
            raise ValueError('N13 repair cannot change science or budget')
        ticket = Path(revision['verification_path'])
        if common.sha256_file(ticket) != revision['verification_sha256'] or common.read_json(ticket)['status'] != 'PASS':
            raise ValueError('N13 repair verification missing or changed')
        expected = revision['repaired_sources']
        for name, sha in revision['dependencies'].items():
            if common.sha256_file(ROOT/name) != sha: raise ValueError('N13 dependency drift: '+name)
    if sources() != expected: raise ValueError('N13 source drift')
    for path, sha in cfg['inputs'].items():
        if common.sha256_file(path) != sha: raise ValueError('N13 input drift: ' + path)
    n12.validate(n12.load())
    child=Path(cfg['student_run']); pointer=common.read_json(child/'CHECKPOINT.json')['current']
    if pointer['sha256'] != cfg['student_endpoint_sha256'] or common.sha256_file(child/pointer['file']) != pointer['sha256']:
        raise ValueError('N13 student endpoint drift')

def phase(event):
    truth = event['truth']; contact = bool(event['contact_now'])
    if truth['dxy'] <= common.SUCCESS_DXY_M and truth['yaw_error_deg'] <= common.SUCCESS_YAW_DEG: return 'endgame'
    if contact or truth['dxy'] <= 0.045: return 'rotation_completion'
    return 'approach'

def decide(rows):
    if len(rows) != 6 or len({r.get('reset_seed') for r in rows}) != 6 or any(not r.get('valid') or not r.get('camera_health_all_valid') for r in rows):
        return {'reading':'technical_failure','reason':'incomplete or unhealthy receipt'}
    counts = {name: sum(q.get('label_valid', False) and q.get('phase') == name for r in rows for q in r['queries']) for name in ('approach','rotation_completion','endgame')}
    label = 'qualified_labels' if all(counts.values()) else 'coverage_mixed'
    return {'reading':label,'phase_valid_labels':counts,'rule':cfg_rule(label)}

def cfg_rule(label):
    return {'qualified_labels':'all six episodes valid and at least one valid label in each targeted phase; prepare a separate training contract',
            'coverage_mixed':'technical validity passes but a targeted phase has no valid label; collect no more data automatically'}[label]
