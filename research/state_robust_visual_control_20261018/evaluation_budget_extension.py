"""Explicit user-approved evaluation time extension; immutable base contracts."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / 'plans/20261018_state_robust_visual_control/recovery_v3'
EXTENSION = PLAN / 'EVALUATION_TIME_EXTENSION_001.json'
EXTENSION_002 = PLAN / 'EVALUATION_TIME_EXTENSION_002.json'
EVALUATOR = ROOT / 'research/state_robust_visual_control_20261018/recovery_evaluation.py'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def apply_extension(contract, protocol, sources):
    if not EXTENSION.exists():
        return contract, sources
    extension = read(EXTENSION)
    encoded = json.dumps({k:v for k,v in extension.items() if k!='digest'},
                         sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False, allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != extension['digest']:
        raise ValueError('Evaluation time extension digest differs')
    if (extension['authority'] != 'USER_DIRECT_EVALUATION_PLUS_3H_20261018'
            or extension['base_contract_digest'] != contract['digest']
            or extension['base_protocol_digest'] != protocol['digest']
            or extension['base_contract_sha256'] != sha(PLAN/'CONTRACT.json')
            or extension['base_protocol_sha256'] != sha(PLAN/'EVALUATION_PROTOCOL.json')):
        raise ValueError('Evaluation time extension authority/base identity differs')
    if (extension['base_caps'] != contract['caps']
            or extension['change'] != dict(field='caps.stage_s.evaluation', before=4800,
                                           delta=10800, after=15600)
            or contract['caps']['stage_s']['evaluation'] != 4800
            or protocol['registered_units'] != 800):
        raise ValueError('Only the approved evaluation stage time may change')
    evaluator = str(EVALUATOR)
    addition = str(Path(__file__).resolve())
    replacements = extension['source_replacements']
    additions = extension['source_additions']
    if set(replacements) != {evaluator} or set(additions) != {addition}:
        raise ValueError('Extension escapes the two-file evaluation scope')
    resolved = dict(sources)
    item = replacements[evaluator]
    if resolved[evaluator] != item['previous_sha256']:
        raise ValueError('Previous evaluator seal identity differs')
    resolved[evaluator] = item['sha256']
    resolved[addition] = additions[addition]
    for path in [evaluator, addition]:
        if not EXTENSION_002.exists() and sha(path) != resolved[path]:
            raise ValueError('Extended evaluator source identity differs')
    snapshot_path = (ROOT/extension['paused_budget']['path']).resolve()
    snapshot_path.relative_to(PLAN.resolve())
    if sha(snapshot_path) != extension['paused_budget']['sha256']:
        raise ValueError('Preserved pre-extension budget differs')
    before = read(snapshot_path)
    current = read(ROOT/'runs/state_robust_p2_recovery_v3_20261018/BUDGET.json')
    if (before['status'] != 'PAUSED' or before['pending'] or before['session_open']
            or current['contract_digest'] != before['contract_digest']
            or before['contract_digest'] != contract['digest']):
        raise ValueError('Exact clean pause snapshot required')
    for key, value in before['actual'].items():
        if current['actual'].get(key,0) < value:
            raise ValueError('Accumulated counters cannot decrease')
    for key, value in before['spent_s'].items():
        if current['spent_s'].get(key,0) < value:
            raise ValueError('Accumulated time cannot decrease')
    for key, value in before['evaluation_completed'].items():
        if current['evaluation_completed'].get(key) != value:
            raise ValueError('Previously committed evaluation unit changed')
    effective = deepcopy(contract)
    effective['caps']['stage_s']['evaluation'] = 15600
    effective['_evaluation_budget_extension_sha256'] = sha(EXTENSION)
    if EXTENSION_002.exists():
        e2 = read(EXTENSION_002)
        encoded2 = json.dumps({k:v for k,v in e2.items() if k!='digest'},
                              sort_keys=True, separators=(',', ':'),
                              ensure_ascii=False, allow_nan=False).encode()
        if hashlib.sha256(encoded2).hexdigest() != e2['digest']:
            raise ValueError('Evaluation recovery extension digest differs')
        if (e2['authority'] != 'USER_DIRECT_CONTINUE_AFTER_SLEEP_IGNORE_TIME_CAP_20261019'
                or e2['base_contract_digest'] != contract['digest']
                or e2['base_protocol_digest'] != protocol['digest']
                or e2['base_extension_001_sha256'] != sha(EXTENSION)):
            raise ValueError('Evaluation recovery authority/base differs')
        if e2['base_effective_caps'] != effective['caps']:
            raise ValueError('Evaluation recovery base caps differ')
        if e2['change'] != dict(evaluation_before=15600, evaluation_after=72000,
                                total_before=31200, total_after=86400):
            raise ValueError('Only authorized recovery time fields may change')
        expected_paths={str(EVALUATOR),str(ROOT/'operations/state_robust_visual_control/evaluation_control.py'),str(Path(__file__).resolve())}
        if set(e2['source_replacements']) != expected_paths:
            raise ValueError('Evaluation recovery source scope differs')
        for path,item in e2['source_replacements'].items():
            if resolved.get(path) != item['previous_sha256'] or sha(Path(path)) != item['sha256']:
                raise ValueError('Evaluation recovery source identity differs: '+path)
            resolved[path]=item['sha256']
        prior=ROOT/e2['prior_incomplete_budget']['path']
        if sha(prior) != e2['prior_incomplete_budget']['sha256']:
            raise ValueError('Prior INCOMPLETE snapshot differs')
        snapshot=read(prior);current_path=ROOT/'runs/state_robust_p2_recovery_v3_20261018/BUDGET.json';current=read(current_path)
        rearmed_path=ROOT/e2['rearmed_budget']['path']
        if sha(rearmed_path) != e2['rearmed_budget']['sha256']:
            raise ValueError('Rearmed budget identity differs')
        rearmed=read(rearmed_path)
        if snapshot['status']!='INCOMPLETE' or (current != snapshot and current != rearmed):
            raise ValueError('Exact INCOMPLETE/rearmed recovery snapshot required')
        effective['caps']['stage_s']['evaluation']=72000
        effective['caps']['total_s']=86400
        effective['_evaluation_budget_extension_002_sha256']=sha(EXTENSION_002)
    # Base digest continues to identify the original scientific design.
    # Extension identity separately records the one authorized resource delta.
    return effective, resolved
