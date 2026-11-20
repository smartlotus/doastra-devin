"""One finite arm callable by the existing owner, after separate source admission.

No provider CLI, environment installation, bootstrap, credentials or native code.
This module supplies a scientific loop, not a production admission claim.
"""
import hashlib
import json
import math
from pathlib import Path
import time
from research.b1_exposure_screen_20261025.worker import aggregate, decide, write_new


def early_retained_dx(rows):
    chosen = [r for r in rows if r['group']=='retained' and r['frame'] < 16]
    if len(chosen)!=120 or len({r['episode_id'] for r in chosen})!=120:
        raise ValueError('Original 120 first16 retained anchors required')
    return sum(abs(r['prediction'][0]-r['target'][0]) for r in chosen)/120


def decision(rows, anchors, draft):
    candidate = aggregate(rows, anchors)
    base = draft['control_reuse']['metrics']
    original = decide(base, candidate)
    early = early_retained_dx(rows)
    early_pass = early <= draft['gates']['first16_retained_dx_mae_limit']
    return {'metrics':candidate, 'early_retained_dx_mae':early,
            'lateral_fit_gate':original['lateral_fit_gate'],
            'retained_fit_gate':original['retained_fit_gate'], 'first16_retained_gate':early_pass,
            'decision':('TRAINING_FIT_SIGNAL_ONLY' if original['lateral_fit_gate'] and
                        original['retained_fit_gate'] and early_pass else 'STOP_EXACT_NEW_ARM'),
            'native_success_measured':False, 'independent_generalization':False}


def run(schedule_path, output, backend, draft, boundary):
    """Owner boundary must enforce the original absolute provider/closeout budget.

    No baseline probe, fresh control, mixed training, retries or recovery here.
    Reuse original predict_raw: fresh lane0, teacher causal memory, RNG preserved.
    """
    raw=Path(schedule_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=draft['schedule']['sha256']:
        raise ValueError('Original schedule bytes required')
    schedule=json.loads(raw)
    if (schedule['seed'],len(schedule['uniform']),schedule['batch_size'],len(schedule['anchors']))!=(1945001,4000,4,908):
        raise ValueError('Original finite scope required')
    out=Path(output); out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    state={'status':'STARTED', 'updates':0, 'update_attempts':0,
           'prediction_attempts':0,'prediction_returns':0, 'automatic_replay':False}
    def check():
        boundary.ensure()  # Existing owner controls absolute clock/STOP/closeout.
        if (out/'STOP').exists(): raise InterruptedError('SCOPED_STOP')
        if time.monotonic()-started >= 1200: raise TimeoutError('FINITE_SCIENTIFIC_WINDOW')
    try:
        check(); write_new(out/'INTENT.json',state.copy())
        restored=backend.restore_initial('dx4_uniform');write_new(out/'INITIAL.json',restored)
        for step in range(1000):
            check();state['update_attempts']+=1
            write_new(out/f'update_{step+1:04d}_START.json',{'step':step+1})
            loss=backend.update(schedule['uniform'][step*4:(step+1)*4])
            if not math.isfinite(loss):raise FloatingPointError('NONFINITE_LOSS')
            state['updates']=step+1
            write_new(out/f'update_{step+1:04d}_RETURN.json',{'step':step+1,'loss':loss})
        check();backend.save(out/'FINAL.pt')
        rows=[]
        for index,anchor in enumerate(schedule['anchors']):
            check();state['prediction_attempts']+=1
            write_new(out/f'anchor_{index:04d}_START.json',{'index':index})
            prediction,target=backend.predict_raw(anchor)
            row={**anchor,'prediction':list(prediction),'target':list(target)}
            write_new(out/f'anchor_{index:04d}.json',row)
            rows.append(row);state['prediction_returns']+=1
        check();state.update(status='COMPLETE_TRAINING_FIT_ONLY',result=decision(rows,schedule['anchors'],draft))
    except BaseException as exc:
        state.update(status='CLOSED_PARTIAL_NO_REPLAY',error_type=type(exc).__name__)
        raise
    finally:
        try: backend.close()
        except BaseException as exc:
            state['close_error_type']=type(exc).__name__
            if state['status']=='COMPLETE_TRAINING_FIT_ONLY':state['status']='RESULTS_SAVED_CLOSE_FAILED'
        state['elapsed_seconds']=time.monotonic()-started
        write_new(out/'TERMINAL.json',state)
    return state
