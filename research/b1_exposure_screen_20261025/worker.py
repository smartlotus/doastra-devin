"""Bounded, single-attempt screen driver; a qualified model backend is required."""
import hashlib
import json
import math
import os
from pathlib import Path
import time

SCHEDULE_SHA = '7208f067f740999d79a9c111f272802596e6051ec1461180e3ccfb7728de2414'


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def aggregate(rows, anchors):
    expected = [(a['episode_id'], a['frame'], a['group']) for a in anchors]
    actual = [(r['episode_id'], r['frame'], r['group']) for r in rows]
    if actual != expected or len(set(expected)) != len(expected):
        raise ValueError('Missing, reordered or repeated diagnostic anchor')
    groups = {}
    for row in rows:
        pred, target = row['prediction'], row['target']
        if len(pred) != 4 or len(target) != 4 or not all(math.isfinite(x) for x in pred+target):
            raise ValueError('Malformed/nonfinite raw-space diagnostic action')
        if row['group'] not in ('lateral','retained'): raise ValueError('Unknown group')
        values = groups.setdefault(row['group'], {}).setdefault(row['episode_id'], [])
        values.append([abs(a-b) for a,b in zip(pred,target)])
    if set(groups) != {'lateral','retained'} or set(groups['lateral']) != set(groups['retained']):
        raise ValueError('Paired per-episode diagnostic groups required')
    result = {}
    for group, episodes in groups.items():
        episode_means = [[sum(v[j] for v in values)/len(values) for j in range(4)] for values in episodes.values()]
        result[group] = [sum(v[j] for v in episode_means)/len(episode_means) for j in range(4)]
    return result


def decide(control, candidate):
    c, t = control['lateral'][0], candidate['lateral'][0]
    fit = c > .01 and t <= .8*c
    retention = all(b <= a+max(.01,.05*a) for a,b in zip(control['retained'],candidate['retained']))
    return {'lateral_fit_gate':fit,'retained_fit_gate':retention,
            'decision':'TRAINING_FIT_SIGNAL_ONLY' if fit and retention else 'STOP_EXACT_SCREEN',
            'independent_generalization':False,'native_success_measured':False}


def execute(schedule_path, output, backend):
    """Production entry rejects altered scope before constructing any policy.

    Backend must qualify before this call, restore independent exact initial state
    for each arm, preserve RNG around predict_raw(), and durably save recovery state.
    This driver alone is not runtime/model qualification.
    """
    raw = Path(schedule_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SCHEDULE_SHA:
        raise ValueError('Frozen schedule required')
    schedule = json.loads(raw)
    if (schedule['updates_per_arm'],schedule['batch_size'],len(schedule['anchors'])) != (1000,4,908):
        raise ValueError('Frozen budget differs')
    return _drive(schedule, output, backend, seconds=1800, clock=time.monotonic)


def _drive(schedule, output, backend, *, seconds, clock):
    """Internal fixture seam; formal callers must use execute(). No retry/resume."""
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    started = clock()
    state = {'status':'RUNNING','active_arm':None,'updates':{'uniform':0,'mixed':0},
             'prediction_attempts':0,'prediction_returns':0,'update_attempts':0,
             'policy_restore_attempts':0,'automatic_replay':False}
    write_new(output/'INTENT.json', {'seconds':seconds,'updates_per_arm':schedule['updates_per_arm']})
    events = (output/'EVENTS.jsonl').open('x',encoding='utf-8')
    summaries = {}; initial = None
    def event(kind, **fields):
        events.write(json.dumps({'event':kind,**fields},allow_nan=False)+'\n')
        events.flush(); os.fsync(events.fileno())
    def boundary():
        if (output/'STOP').exists(): raise InterruptedError('SCOPED_STOP')
        if clock()-started >= seconds: raise TimeoutError('FINITE_EXECUTION_BUDGET')
    def evaluate(label):
        rows=[]
        for index, anchor in enumerate(schedule['anchors']):
            boundary(); state['prediction_attempts']+=1
            event('PREDICTION_STARTED',label=label,index=index)
            prediction,target=backend.predict_raw(anchor)
            row={**anchor,'prediction':list(prediction),'target':list(target)}
            # Persist each returned observation before advancing to the next one.
            write_new(output/f'{label}_{index:04d}.json',row)
            rows.append(row); state['prediction_returns']+=1
        result=aggregate(rows,schedule['anchors'])
        write_new(output/f'{label}_METRICS.json',result)
        return result
    try:
        for arm in ('uniform','mixed'):
            boundary(); state['active_arm']=arm; state['policy_restore_attempts']+=1
            event('RESTORE_STARTED',arm=arm)
            identity=backend.restore_initial(arm)
            if initial is None: initial=identity
            elif identity != initial: raise ValueError('Paired initial state differs')
            write_new(output/f'{arm}_INITIAL.json',identity)
            if arm=='uniform': summaries['baseline']=evaluate('baseline')
            windows=schedule[arm]; batch=schedule['batch_size']
            if len(windows) != schedule['updates_per_arm']*batch:
                raise ValueError('Incomplete schedule')
            for step in range(schedule['updates_per_arm']):
                boundary(); state['update_attempts']+=1
                event('UPDATE_STARTED',arm=arm,step=step+1)
                loss=float(backend.update(windows[step*batch:(step+1)*batch]))
                if not math.isfinite(loss): raise FloatingPointError('NONFINITE_LOSS')
                state['updates'][arm]=step+1
                event('UPDATE_RETURNED',arm=arm,step=step+1,loss=loss)
            boundary(); backend.save(output/f'{arm}_FINAL.pt')
            summaries[arm]=evaluate(arm)
            backend.close(); state['active_arm']=None
        boundary()
        state.update(status='COMPLETE_TRAINING_FIT_SCREEN_ONLY',metrics=summaries,
                     decision=decide(summaries['uniform'],summaries['mixed']))
    except BaseException as exc:
        state.update(status='CLOSED_PARTIAL_NO_REPLAY',error_type=type(exc).__name__)
        if state['active_arm'] is not None:
            try: backend.save(output/'PARTIAL.pt'); state['partial_saved']=True
            except BaseException as save_error:
                state['partial_saved']=False; state['save_error_type']=type(save_error).__name__
        raise
    finally:
        try: backend.close()
        except BaseException as close_error:
            state['close_error_type']=type(close_error).__name__
            if state['status']=='COMPLETE_TRAINING_FIT_SCREEN_ONLY':
                state['status']='RESULTS_SAVED_CLOSE_FAILED'
        state['elapsed_seconds']=clock()-started
        write_new(output/'TERMINAL.json',state)
        events.close()
    return state
