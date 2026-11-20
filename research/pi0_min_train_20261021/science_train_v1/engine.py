"""Fixed250 boundary driver; production compute is supplied by Pi0Backend only."""
import json
import os
from pathlib import Path
import time
from .state import REAL,SYNTHETIC,validate,learning_rate
from research.pi0_min_train_20261021.science_next.durable import write,plain


def run(output,backend,data,checkpoints,*,resume=None,stop_requested=lambda:False):
    kind=checkpoints.kind;identity=checkpoints.identity
    if backend.execution_kind!=kind:raise ValueError('Backend mode differs')
    if kind==REAL:
        from .backend import Pi0Backend
        from research.pi0_min_train_20261021.science_next.data import CommonData
        if not isinstance(backend,Pi0Backend) or not isinstance(data,CommonData):
            raise ValueError('Real mode requires exact pi0 backend/common reader')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write(output/'OPENED.json',dict(identity=identity,execution_kind=kind,epoch=time.time()))
    step=0;start_step=0;metrics=[];last=None;phase='INITIALIZING';started=time.monotonic()
    def event(name,**values):
        with (output/'CALLS.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(plain(dict(event=name,execution_kind=kind,**values)),allow_nan=False)+'\n')
            f.flush();os.fsync(f.fileno())
    def payload():
        return dict(schema='pi0.common96.fullstate.v1',execution_kind=kind,identity=identity,
          step=step,schedule=dict(total_updates=250,next_update=step+1,next_lr=learning_rate(step+1) if step<250 else None),
          counts=dict(updates=step,forwards=step,backwards=step,sampled_windows=step),
          boundary='OPTIMIZER_RETURNED_GRADIENTS_CLEARED',accumulation=1,
          data_state=data.state(),backend=backend.snapshot(),metrics=metrics,
          charged_work=dict(lineage_optimizer_returns=step,attempt_optimizer_returns=step-start_step,
                            current_attempt_elapsed_seconds=time.monotonic()-started))
    try:
        if resume is not None:
            # Only a deliberately paused, fully persisted boundary may continue.
            permit=json.loads(Path(resume).read_text())
            if (permit['status']!='PAUSED_DURABLE' or permit['identity']!=identity
                    or permit['execution_kind']!=kind):raise ValueError('Explicit safe pause receipt required')
            saved=checkpoints.load(permit['checkpoint_receipt'])
            if saved['step']!=permit['step']:raise ValueError('Pause/checkpoint step differs')
            write(Path(resume).with_name(Path(resume).name+'.RESUME_CLAIM.json'),
                  dict(output=str(output.resolve()),identity=identity,epoch=time.time()))
            backend.restore(saved['backend']);data.restore(saved['data_state'])
            step=saved['step'];metrics=saved['metrics'];last=permit['checkpoint_receipt']
            start_step=step
        else:
            phase='SAVING_BOUNDARY'
            last=checkpoints.save(payload(),'step000')['receipt_path']
        while step<250:
            if stop_requested():
                phase='SAVING_BOUNDARY'
                # A new pause generation is allowed; every generation is retained.
                label='pause_'+str(step)+'_'+str(time.time_ns())
                last=checkpoints.save(payload(),label)['receipt_path']
                result=dict(status='PAUSED_DURABLE',step=step,identity=identity,
                            execution_kind=kind,checkpoint_receipt=last)
                write(output/'RESULT.json',result);return result
            phase='UPDATE_IN_FLIGHT'
            event('update_reserved',update=step+1)
            raw,sample=data.next_raw()
            info=backend.update(raw,learning_rate(step+1),event)
            step+=1;metrics.append(dict(update=step,sample=sample,lr=learning_rate(step),**info))
            event('optimizer_boundary',update=step)
            phase='SAFE_BOUNDARY'
            if step in (125,250):
                phase='SAVING_BOUNDARY'
                last=checkpoints.save(payload(),'step'+str(step).zfill(3))['receipt_path']
        result=dict(status='TRAINING250_DURABLE' if kind==REAL else 'SYNTHETIC250_DRIVER_COMPLETE',
                    step=step,execution_kind=kind,identity=identity,checkpoint_receipt=last,
                    actual_optimizer_updates=step-start_step if kind==REAL else 0,
                    lineage_optimizer_updates=step if kind==REAL else 0,
                    synthetic_updates=step-start_step if kind==SYNTHETIC else 0)
        write(output/'RESULT.json',result);return result
    except BaseException as error:
        # No snapshot is taken after an uncertain/partially executed update.
        result=dict(status='PERSISTENCE_PENDING_NO_COMPUTE_RETRY' if phase=='SAVING_BOUNDARY'
                    else 'UNKNOWN_IN_FLIGHT_NO_AUTOMATIC_REPLAY',phase=phase,step=step,
                    execution_kind=kind,identity=identity,error_type=type(error).__name__,
                    last_committed_checkpoint=last)
        write(output/'FAILED.json',result)
        raise
