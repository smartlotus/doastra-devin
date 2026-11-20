"""Recompute paired screen metrics from complete, hash-verified receipts."""
import hashlib
import json
import math
from pathlib import Path
import tarfile
from .readback import read_archive
from .worker import SCHEDULE_SHA,aggregate,decide

def same_metrics(actual,stored):
    # CPython3.12+ sum uses compensated float accumulation; the local3.11
    # recomputation differs at roundoff. This is an arithmetic check only;
    # decision thresholds and raw targets remain unchanged.
    return set(actual)==set(stored) and all(len(actual[k])==len(stored[k]) and
        all(math.isclose(a,b,rel_tol=0,abs_tol=1e-12) for a,b in zip(actual[k],stored[k])) for k in actual)

def audit(root,schedule_path,targets):
    """Caller must independently bind provider kernel/version/source before use.

    targets maps (episode_id,frame) to independently verified original training
    actions; the archive's own targets cannot establish input identity.
    """
    raw=Path(schedule_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SCHEDULE_SHA:raise ValueError('Schedule differs')
    schedule=json.loads(raw);root=Path(root)
    receipt=json.loads((root/'ARCHIVE.json').read_text())
    members,docs=read_archive(root/'RESULTS.tar',receipt)
    child=docs['CHILD_EXIT.json'];sup=docs['SUPERVISOR_INTENT.json']
    if child['returncode']!=0 or child['timed_out'] or child['forced_kill']:
        raise ValueError('Incomplete child')
    if (sup['seconds'],sup['shutdown_grace'],sup['automatic_replay'])!=(1800,30,False):
        raise ValueError('Supervisor scope differs')
    final=docs['result/TERMINAL.json']
    if (final['status'],final['updates'],final['update_attempts'],final['prediction_attempts'],
        final['prediction_returns'],final['policy_restore_attempts'],final['automatic_replay'])!=(
        'COMPLETE_TRAINING_FIT_SCREEN_ONLY',{'uniform':1000,'mixed':1000},2000,2724,2724,2,False):
        raise ValueError('Incomplete or excess operations')
    if any('PARTIAL' in k for k in members):raise ValueError('Partial screen')
    initial=docs['result/uniform_INITIAL.json']
    if initial!=docs['result/mixed_INITIAL.json']:raise ValueError('Unpaired initial states')
    metrics={}
    expected_events=[]
    for arm in ('uniform','mixed'):
        if 'result/'+arm+'_FINAL.pt' not in members:raise ValueError('Endpoint checkpoint missing')
        expected_events.append(('RESTORE_STARTED',arm,None,None))
        if arm=='uniform':
            expected_events.extend(('PREDICTION_STARTED',None,'baseline',i) for i in range(908))
        for step in range(1,1001):
            expected_events.extend([(kind,arm,None,step) for kind in ('UPDATE_STARTED','UPDATE_RETURNED')])
        expected_events.extend(('PREDICTION_STARTED',None,arm,i) for i in range(908))
    with tarfile.open(root/'RESULTS.tar') as archive:
        rows=[json.loads(line) for line in archive.extractfile('result/EVENTS.jsonl')]
    actual=[(r['event'],r.get('arm'),r.get('label'),r.get('step',r.get('index'))) for r in rows]
    if actual!=expected_events:raise ValueError('Operation journal differs')
    for label in ('baseline','uniform','mixed'):
        rows=[docs[f'result/{label}_{i:04d}.json'] for i in range(908)]
        for row in rows:
            if row['target']!=targets[(row['episode_id'],row['frame'])]:raise ValueError('Original target differs')
        metrics[label]=aggregate(rows,schedule['anchors'])
        if not same_metrics(metrics[label],docs['result/'+label+'_METRICS.json']):raise ValueError('Stored metrics differ')
    decision=decide(metrics['uniform'],metrics['mixed'])
    if any(not same_metrics(metrics[k],final['metrics'][k]) for k in metrics) or decision!=final['decision']:
        raise ValueError('Final aggregation differs')
    return {'status':'COMPLETE_TRAINING_FIT_SCREEN_ONLY','metrics':metrics,'decision':decision,
            'archive_sha256':receipt['sha256'],'member_count':len(members),
            'provider_identity_verified_by_this_function':False,'arithmetic_check_abs_tolerance':1e-12,
            'max_metric_recompute_difference':max(abs(v-final['metrics'][label][group][i])
                for label in metrics for group in metrics[label] for i,v in enumerate(metrics[label][group]))}
