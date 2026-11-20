"""Remote child entry: finite qualification or separately admitted screen."""
import argparse
import json
from pathlib import Path
from .worker import write_new, execute


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('qualify','screen'),required=True)
    p.add_argument('--inputs',required=True);p.add_argument('--dataset',required=True)
    p.add_argument('--state',required=True);p.add_argument('--schedule',required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    base=Path(a.inputs);out=Path(a.output)
    # Qualification is a new one-construction/one-update/two-anchor operation,
    # not a replay of the old B1offline16 or ACT-TIME qualification.
    if a.mode=='qualify':
        out.mkdir(parents=True,exist_ok=False)
        write_new(out/'INTENT.json',{'scope':'B1_EXPOSURE_BACKEND_QUAL001',
            'policy_construction_cap':1,'optimizer_update_cap':1,'anchor_prediction_cap':2,
            'native_calls':0,'automatic_replay':False})
    backend=None;state={'status':'PREFLIGHT','restore_attempts':0,'update_attempts':0,'probe_attempts':0}
    try:
        from .backend import Backend,restore_pair_state
        expected=json.loads((base/'EXPECTED_MODEL.json').read_text())
        backend=Backend(a.dataset,base/'first_inference',expected,base/'environment_source.py',a.state)
        if a.mode=='screen':return execute(a.schedule,out,backend)
        from .worker import SCHEDULE_SHA
        import hashlib
        raw=Path(a.schedule).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=SCHEDULE_SHA:raise ValueError('Wrong schedule')
        schedule=json.loads(raw);anchor=schedule['anchors'][0]
        state['restore_attempts']=1;write_new(out/'RESTORE_STARTED.json',state)
        initial=backend.restore_initial('uniform');write_new(out/'INITIAL.json',initial)
        state['probe_attempts']=1;write_new(out/'PROBE0_STARTED.json',state)
        prediction,target=backend.predict_raw(anchor)
        write_new(out/'PROBE0.json',{'anchor':anchor,'prediction':prediction,'target':target})
        state['update_attempts']=1;write_new(out/'UPDATE_STARTED.json',state)
        loss=backend.update(schedule['uniform'][:4]);write_new(out/'UPDATE_RETURNED.json',{'loss':loss})
        state['probe_attempts']=2;write_new(out/'PROBE1_STARTED.json',state)
        prediction,target=backend.predict_raw(anchor)
        write_new(out/'PROBE1.json',{'anchor':anchor,'prediction':prediction,'target':target})
        backend.save(out/'QUAL_UPDATED.pt')
        restored=restore_pair_state(backend.policy,backend.optimizer,backend.original)
        if initial!=restored:raise ValueError('Original full state failed to restore after update')
        state.update(status='GPU_BACKEND_QUALIFIED_NOT_SCREEN_RESULT',restored=restored,runtime=backend.runtime)
    except BaseException as e:
        state.update(status='FAILED_NO_REPLAY',error_type=type(e).__name__)
        if a.mode=='qualify' and backend is not None:
            try:backend.save(out/'PARTIAL.pt');state['partial_saved']=True
            except BaseException as save_error:state['save_error_type']=type(save_error).__name__
        raise
    finally:
        if backend is not None:backend.close()
        if a.mode=='qualify':write_new(out/'TERMINAL.json',state)


if __name__=='__main__':main()
