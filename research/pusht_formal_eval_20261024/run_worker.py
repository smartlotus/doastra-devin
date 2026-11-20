"""Cloud-side entry for an explicitly bound eval deployment; no VM operations."""
from pathlib import Path
import argparse
import uuid
from .ledger import read, file_sha, digest, durable_new, Ledger


def asset(root, row):
    path=(root/row['path']).resolve();path.relative_to(root)
    if path.stat().st_size!=row['bytes'] or file_sha(path)!=row['sha256']:
        raise ValueError('Bound eval asset changed')
    return path


def validate(root, config):
    root=Path(root).resolve()
    if config.get('status')!='FROZEN_EVAL_DEPLOYMENT':raise ValueError('Actual frozen deployment required')
    if set(config['models'])!={'24_7101','96_7101','24_7102','96_7102'}:
        raise ValueError('Actual four-model input set required')
    for name,sha in config['source_sha256'].items():
        path=(root/name).resolve();path.relative_to(root)
        if file_sha(path)!=sha:raise ValueError('Frozen eval source differs: '+name)
    own=Path(__file__).resolve()
    if config['source_sha256'].get(own.relative_to(root).as_posix())!=file_sha(own):
        raise ValueError('Executing entry must be sealed')
    keys=('contract','qualification','training','native_manifest','runtime_manifest')
    paths={k:asset(root,config[k]) for k in keys}
    contract=read(paths['contract']);training=read(paths['training'])
    from .models import validate as validate_model
    for name,bindings in config['models'].items():
        _,model,_=validate_model(root,bindings,training,name)
        expected=contract['model_bindings'][name]
        if any(model.get(k)!=v for k,v in expected.items()):
            raise ValueError('Eval contract differs from actual final model')
    from .qualify import validate_plan
    validate_plan(root,read(paths['qualification']))
    output=(root/config['output']).resolve();output.relative_to(root)
    return paths,output


def run(root, config):
    root=Path(root).resolve();paths,output=validate(root,config)
    contract=read(paths['contract']);decision=read(paths['qualification'])
    # Validate the exact matrix and unresolved OPEN before any model construction.
    Ledger(output/'evaluation',contract).next_unit()
    from .evaluate import event_writer
    from .models import load
    from .worker import execute_loaded, ScopedWorkerStop
    from research.act_time_20261021.formal_native import Native
    from research.pusht_formal_act_20261024.portable_unit.access_boundary import from_manifest, complete_unit, ScopedStop
    from research.pusht_formal_act_20261024.portable_unit.provider_persistence import Publisher
    runtime=read(paths['runtime_manifest']);boundary=from_manifest(root,runtime)
    publisher=Publisher.from_manifest(root,runtime,boundary)
    attempt=output/'loads'/uuid.uuid4().hex;attempt.mkdir(parents=True)
    event,counts=event_writer(attempt/'EVENTS.jsonl',{'model_load_entered':4})
    models={}
    try:
        for name in decision['model_order']:
            if (output/'STOP').exists() or (boundary.base/'STOP').exists():
                raise ScopedWorkerStop()
            with complete_unit(boundary):
                models[name]=load(root,config['models'][name],read(paths['training']),name,event)
        def before(unit):
            if (boundary.base/'STOP').exists():raise ScopedWorkerStop()
            try:
                with complete_unit(boundary):pass
            except ScopedStop as error:
                raise ScopedWorkerStop() from error
        result=execute_loaded(root,contract,decision,output,models,
            lambda event:Native(paths['native_manifest'],event),publisher,before_unit=before)
        durable_new(attempt/'RESULT.json',dict(config_sha256=digest(config),status=result['status'],counts=counts))
        return result
    except (ScopedWorkerStop,ScopedStop):
        result=dict(status='PAUSED_BEFORE_MODEL_WORK_COMPLETE',summary=Ledger(output/'evaluation',contract).summary())
        durable_new(attempt/'RESULT.json',dict(config_sha256=digest(config),status=result['status'],counts=counts))
        return result
    except BaseException as error:
        durable_new(attempt/'ERROR.json',dict(error_type=type(error).__name__,counts=counts))
        raise
    finally:
        models.clear()  # Host must still verify this exact worker process exited.


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--config',required=True)
    args=parser.parse_args();run(args.root,read(args.config))
