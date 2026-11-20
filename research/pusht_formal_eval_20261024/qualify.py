"""Four H6 queries on the pinned replay fixture, never on confirmation roots."""
import importlib.util
import sys
import time
from pathlib import Path
from .ledger import durable_new, read, file_sha, digest
from .evaluate import event_writer
from research.act_time_20261021.serving import Serving


def validate_plan(root, decision):
    root=Path(root).resolve()
    if (decision.get('status')!='FOUR_MODEL_PREFIX_FROZEN' or decision.get('fixture_root')!=2036102999
            or decision.get('model_order')!=['24_7101','96_7101','24_7102','96_7102']
            or decision.get('neural_queries')!=4 or decision.get('native_output_actions_executed')!=0):
        raise ValueError('Exact four-model qualification scope required')
    path=(root/decision['source_gate']).resolve();path.relative_to(root)
    if file_sha(path)!=decision['source_gate_sha256']:raise ValueError('Pinned native source gate differs')
    source=(root/decision['source_package']).resolve();source.relative_to(root)
    if not source.is_dir():raise ValueError('Qualification source package not staged')
    if decision['source_contract']['fixture_root']!=2036102999:
        raise ValueError('Qualification fixture cannot use confirmation roots')
    return path,source


def qualify(root,contract,decision,output,models):
    gate_path,package=validate_plan(root,decision)
    from research.pusht_act_pool_20261021.portable_unit.manifest import digest as producer_digest
    from research.pusht_act_pool_20261021.portable_unit.state import fingerprint
    if set(models)!=set(decision['model_order']):raise ValueError('Four actual final models required')
    for key,(model,stats,identity) in models.items():
        bound=contract['model_bindings'][key]
        if (any(identity.get(k)!=bound[k] for k in ('model_id','dose','seed','step','checkpoint_sha256','normalization_sha256'))
                or fingerprint(model.state_dict())!=bound['tensor_fingerprint']
                or producer_digest(stats)!=bound['normalization_sha256']
                or model.training or any(p.requires_grad for p in model.parameters())):
            raise ValueError('Actual frozen model/statistics identity differs')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    durable_new(output/'OPEN.json',dict(contract_sha256=digest(contract),decision_sha256=digest(decision)))
    sys.path.insert(0,str(package.parent));sys.path.insert(0,str(package));sys.path.insert(0,str(Path(root)))
    spec=importlib.util.spec_from_file_location('eval384_source_gate',gate_path)
    gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
    status=gate.run(package,output/'native',decision['source_contract'],time.time()+180)
    if status!='PASS_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION':
        raise ValueError('Actual native fixture replay failed')
    import numpy as np
    import torch
    from scripts.colab_cli_20261020 import saved_timing_native as loader
    from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy
    from research.pusht_act_pool_20261021.portable_unit.vendor_act import seed_all
    _,trace,frames=loader.load_fixture(package/'qualification_fixture.tar',decision['source_contract']['fixture_sha256'])
    event,counts=event_writer(output/'NEURAL_EVENTS.jsonl',{'query_entered':4})
    rows={}
    for key in decision['model_order']:
        model,stats,identity=models[key];before=fingerprint(model.state_dict())
        inputs=observation_numpy(frames[0]['pixels'],np.asarray(trace['states'][0]['joint_state'],np.float32),stats)
        batch={k:torch.from_numpy(v[None]).to('cuda') for k,v in inputs.items()}
        seed_all(2036102999+1000000+7101)
        serving=Serving(model,'ACT_H6',identity,stats['action'],event_sink=event)
        try:
            serving.reset('qualification:'+key,1000);row=serving.step(batch)
            if row['query_count']!=1 or any(v['s']!=0 or v['j']!=0 for v in row['contributions']):
                raise ValueError('Qualification serving state differs')
            rows[key]=dict(identity=identity,row=row,predictions=serving.predictions,executed_on_native=False)
        finally:serving.close()
        if fingerprint(model.state_dict())!=before:raise ValueError('Qualification mutated model')
    if counts.get('query_entered')!=4 or counts.get('query_returned')!=4:
        raise ValueError('Actual qualification query count differs')
    result=dict(status='FOUR_MODEL_NATIVE_PREFIX_PASS',contract_sha256=digest(contract),decision_sha256=digest(decision),
        source_result_sha256=file_sha(output/'native/RESULT.json'),models=rows,counts=counts,
        native_output_actions_executed=0,formal_units_opened=0,optimizer_updates=0)
    durable_new(output/'RESULT.json',result)
    return result
