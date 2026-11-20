"""Fixed 24-unit ledger and paired development analysis; no dropped failures."""
from itertools import product
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic, read
from .inputs import specification
from .legal import METRIC
from research.pusht_act_pool_20261021.portable_unit.manifest import inside, sha
import numpy as np


def audit_candidates(directory,row):
    path=inside(directory,row['trajectory_path'])
    if sha(path)!=row['trajectory_sha256']:
        raise ValueError('Trajectory bytes changed')
    with np.load(path,allow_pickle=False) as saved:
        chunks=saved['physical_candidates'];mask=saved['legal_mask'];actions=saved['action_xy']
        if chunks.ndim!=3 or chunks.shape[1:]!=(6,2) or mask.shape!=chunks.shape[:2] or mask.dtype!=np.bool_:
            raise ValueError('Candidate array shape/mask differs')
        actual=np.isfinite(chunks).all(2)&(np.abs(chunks)<=1).all(2)
        if not np.array_equal(mask,actual):raise ValueError('Saved legality mask differs from vectors')
        total=int(actual.size);legal=int(actual.sum());executed=len(actions)
        if actions.shape!=(executed,2) or not np.isfinite(actions).all() or executed>total:
            raise ValueError('Executed action array invalid')
        flat=chunks.reshape(-1,2)
        if not np.array_equal(actions,flat[:executed]):raise ValueError('Executed actions differ from candidate lanes')
        m=row['candidate_metric']
        if any(m.get(k)!=v for k,v in dict(L=legal,T=total,executed_vectors=executed,unexecuted_candidates=total-executed).items()):
            raise ValueError('Candidate summary differs from actual arrays')
        if row['status']=='VALID_FAILURE':
            if total<6 or legal==total or not np.isfinite(chunks).all() or actual[-1].all() or executed!=total-6 or not actual[:-1].all():
                raise ValueError('Finite refusal must reject the entire final chunk')
        if row['status']=='VALID' and (not actual.all() or total-executed>=6):
            raise ValueError('Valid trajectory has rejected/extra query candidates')
        return dict(L=legal,T=total,executed_vectors=executed,unexecuted_candidates=total-executed)


def units(c):
    specification(c)
    roots = c['development_roots']
    if roots is None or len(roots) != 6 or len(set(roots)) != 6:
        raise ValueError('UNBOUND development roots')
    return [dict(id=f'{arm}-{root}-{cond}', arm=arm, root=root, condition=cond)
            for arm, root, cond in product(c['arms'], roots, c['conditions'])]


def open_unit(directory, unit):
    # An OPENED attempt cannot be silently replayed after a crash.
    atomic(directory/(unit['id']+'.OPENED.json'), unit)


def record(directory, unit, result):
    if read(directory/(unit['id']+'.OPENED.json')) != unit:
        raise ValueError('Wrong opened unit')
    if result.get('unit') != unit or result.get('status') not in ('VALID', 'VALID_FAILURE', 'INVALID', 'UNKNOWN'):
        raise ValueError('Explicit unit disposition required')
    if result['status'] in ('VALID', 'VALID_FAILURE'):
        if (type(result.get('success')) is not bool
                or not result.get('trajectory_sha256') or not result.get('initial_state_sha256')):
            raise ValueError('Valid episode needs outcome, legality and trajectory identities')
    atomic(directory/(unit['id']+'.RESULT.json'), result)


def analyze(c, directory):
    if c.get('legal_metric') != METRIC:
        raise ValueError('UNBOUND or unsupported legal metric; do not infer denominator')
    expected = units(c); rows = {}
    expected_names = {x['id']+'.RESULT.json' for x in expected}
    if any(p.name not in expected_names for p in directory.glob('*.RESULT.json')):
        raise ValueError('Unregistered evaluation result')
    for unit in expected:
        p = directory/(unit['id']+'.RESULT.json')
        row = read(p) if p.exists() else dict(unit=unit, status='UNKNOWN' if (directory/(unit['id']+'.OPENED.json')).exists() else 'NOT_RUN')
        if (directory/(unit['id']+'.STORAGE_UNKNOWN.json')).exists():
            row=dict(row,status='UNKNOWN',storage_unknown=True)
        if row['unit'] != unit or row['status'] not in ('VALID', 'VALID_FAILURE', 'INVALID', 'UNKNOWN', 'NOT_RUN'):
            raise ValueError('Evaluation identity/status drift')
        rows[unit['id']] = row
    complete = all(r['status'] in ('VALID', 'VALID_FAILURE') for r in rows.values())
    success = {a: 0 for a in c['arms']}; legal = {a:dict(L=0,T=0) for a in c['arms']}
    by_condition = {a: {cond: 0 for cond in c['conditions']} for a in c['arms']}
    for row in rows.values():
        metric=row.get('candidate_metric')
        if metric is not None:
            audit_candidates(directory,row)
            if metric['metric'] != METRIC or any(type(metric[k]) is not int for k in ('L','T')) or not 0 <= metric['L'] <= metric['T'] or metric['T'] % 6:
                raise ValueError('Invalid candidate-vector denominator')
            for k in ('L','T'): legal[row['unit']['arm']][k] += metric[k]
        if row['status'] not in ('VALID', 'VALID_FAILURE'):
            continue
        if type(row.get('success')) is not bool or not row.get('trajectory_sha256'):
            raise ValueError('Invalid typed outcome')
        a = row['unit']['arm']; success[a] += row['success']
        if metric is None:
            raise ValueError('Missing actual candidate denominator')
        if row['status']=='VALID_FAILURE' and row['success']:
            raise ValueError('Refusal cannot be success')
        by_condition[a][row['unit']['condition']] += row['success']
    pair_mask=[]
    for root, cond in product(c['development_roots'], c['conditions']):
        pair = [rows[f'{a}-{root}-{cond}'] for a in c['arms']]
        pair_mask.append(dict(root=root,condition=cond,included=all(x['status'] in ('VALID','VALID_FAILURE') for x in pair),
                              dispositions=[x['status'] for x in pair]))
        if all(x['status'] in ('VALID','VALID_FAILURE') for x in pair):
            if not pair[0].get('initial_state_sha256') or pair[0]['initial_state_sha256'] != pair[1].get('initial_state_sha256'):
                raise ValueError('Paired initial state mismatch')
    signal = complete and success['C1']-success['C0'] >= 2 and all(
        by_condition['C1'][k] >= by_condition['C0'][k] for k in c['conditions']) and all(legal[a]['T']>0 and 100*legal[a]['L']>=95*legal[a]['T'] for a in c['arms'])
    return dict(status='DEVELOPMENT_SIGNAL' if signal else ('VALID_NEGATIVE' if complete else 'INCOMPLETE'),
                independent_roots=6, paired_cases=12, expected_episodes=24,
                valid=sum(r['status'] in ('VALID','VALID_FAILURE') for r in rows.values()),
                refusal_episodes=sum(r['status']=='VALID_FAILURE' for r in rows.values()),
                weighting='candidate-vector pooled; longer trajectories contribute more',
                common_pair_mask=pair_mask,
                successes=success, legal_metric=METRIC, legal=legal,
                condition_successes=by_condition, rows=list(rows.values()), independent_confirmation=False)
