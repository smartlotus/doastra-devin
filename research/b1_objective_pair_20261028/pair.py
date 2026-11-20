"""Minimal owner-callable paired scientific loop; no provider entrypoint."""
import hashlib
import json
import math
from pathlib import Path
import time
from research.b1_exposure_screen_20261025.worker import aggregate,decide,write_new
from research.b1_objective_weight_20261028.arm import early_retained_dx


def load_schedule(path,expected_sha):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Original saved schedule differs')
    schedule=json.loads(raw)
    if (schedule['seed'],schedule['updates_per_arm'],schedule['batch_size'],schedule['horizon'],
        len(schedule['uniform']),len(schedule['anchors']))!=(1945001,1000,4,16,4000,908):
        raise ValueError('Original fixed uniform scope required')
    # Same immutable sequence is supplied to each arm. No mixed schedule is read.
    return tuple(tuple((w['episode_id'],w['start_frame'])) for w in schedule['uniform']),schedule['anchors']


def windows(sequence,step):
    if type(step) is not int or not 0<=step<1000:raise ValueError('Fixed update cursor required')
    return [{'episode_id':k,'start_frame':t} for k,t in sequence[step*4:(step+1)*4]]


def paired_decision(rows,anchors,contract):
    metrics={arm:aggregate(rows[arm],anchors) for arm in ('uniform','dx4')}
    result=decide(metrics['uniform'],metrics['dx4'])
    early={arm:early_retained_dx(rows[arm]) for arm in ('uniform','dx4')}
    cap=contract['gates']['first16_retained_dx_mae_absolute_limit']
    first16=early['dx4']<=cap
    return {'metrics':metrics,'early_retained_dx_mae':early,'first16_retained_gate':first16,
            'first16_absolute_limit':cap,'lateral_fit_gate':result['lateral_fit_gate'],
            'retained_fit_gate':result['retained_fit_gate'],
            'decision':('TRAINING_FIT_SIGNAL_ONLY' if first16 and result['lateral_fit_gate'] and
                        result['retained_fit_gate'] else 'STOP_EXACT_NEW_PAIR'),
            'native_success_measured':False,'independent_generalization':False}


def run(schedule_path,output,backend,contract,boundary):
    """Root must first bind source, supervise and admit the full2400/900 path.

    Boundary.ensure retains the original absolute provider clock and guards.
    The internal600s clock covers the whole pair. The entry boundary starts
    before heavy imports/backend construction and is therefore stricter.
    """
    sequence,anchors=load_schedule(schedule_path,contract['schedule']['sha256'])
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();initial=None;rows={}
    state={'status':'STARTED','updates':{'uniform':0,'dx4':0},'update_attempts':0,
           'prediction_attempts':0,'prediction_returns':0,'restores':0,'automatic_replay':False}
    def check():
        boundary.ensure()
        if (out/'STOP').exists():raise InterruptedError('SCOPED_STOP')
        if time.monotonic()-started>=600:raise TimeoutError('WHOLE_PAIR_SCIENTIFIC_WINDOW')
    try:
        check();write_new(out/'INTENT.json',state.copy())
        for arm in ('uniform','dx4'):
            check();state['active_arm']=arm;state['restores']+=1
            write_new(out/f'{arm}_RESTORE_START.json',{'arm':arm,'attempt':state['restores']})
            identity=backend.restore_initial(arm)
            pair_identity={k:identity[k] for k in ('restored','runtime')}
            if initial is None:initial=pair_identity
            elif pair_identity!=initial:raise ValueError('Different initializer/RNG/runtime across arms')
            write_new(out/f'{arm}_INITIAL.json',identity)
            for step in range(1000):
                check();state['update_attempts']+=1
                write_new(out/f'{arm}_update_{step+1:04d}_START.json',{'arm':arm,'step':step+1})
                loss=backend.update(windows(sequence,step))
                if not math.isfinite(loss):raise FloatingPointError('NONFINITE_LOSS')
                state['updates'][arm]=step+1
                write_new(out/f'{arm}_update_{step+1:04d}_RETURN.json',{'arm':arm,'step':step+1,'loss':loss})
            check();backend.save(out/f'{arm}_FINAL.pt')
            arm_rows=[]
            for i,anchor in enumerate(anchors):
                check();state['prediction_attempts']+=1
                write_new(out/f'{arm}_anchor_{i:04d}_START.json',{'arm':arm,'index':i})
                prediction,target=backend.predict_raw(anchor)
                row={**anchor,'prediction':list(prediction),'target':list(target)}
                write_new(out/f'{arm}_anchor_{i:04d}.json',row)
                arm_rows.append(row);state['prediction_returns']+=1
            rows[arm]=arm_rows
            check();backend.close();state['active_arm']=None
        check()
        state.update(status='COMPLETE_PAIRED_TRAINING_FIT_ONLY',result=paired_decision(rows,anchors,contract))
    except BaseException as exc:
        state.update(status='CLOSED_PARTIAL_NO_REPLAY',error_type=type(exc).__name__)
        raise
    finally:
        try:backend.close()
        except BaseException as exc:
            state['close_error_type']=type(exc).__name__
            if state['status']=='COMPLETE_PAIRED_TRAINING_FIT_ONLY':state['status']='RESULTS_SAVED_CLOSE_FAILED'
        state['elapsed_seconds']=time.monotonic()-started
        write_new(out/'TERMINAL.json',state)
    return state
