"""Approved same-scope source replay plus three unexecuted neural queries."""
import importlib.util
import sys
import time
from pathlib import Path
from .formal_contract import read,file_sha,digest
from .formal_ledger import durable_new
from .formal_evaluate import event_writer
from .serving import ARMS,Serving


def qualify(root,contract,output,model,stats,identity):
    import numpy as np
    import torch
    root=Path(root);output=Path(output)
    if output.exists():raise FileExistsError('Qualification already opened; no replay')
    decision=read(root/contract['bindings']['qualification_plan']['path'])
    if decision['status']!='R0_ADOPTED_IN_SCOPE_PREFIX_NOT_EXECUTED' or decision['fixture_root']!=2036102999:
        raise ValueError('Qualification scope differs')
    source=root/'qualification_source';package=source/'fixture_package'
    sys.path.insert(0,str(source));sys.path.insert(0,str(package))
    sys.path.insert(0,str(root))  # Shared helper packages and ACT live under one sealed root.
    gate_path=root/decision['source_gate']
    if file_sha(gate_path)!=decision['source_gate_sha256']:raise ValueError('Original qualification gate differs')
    spec=importlib.util.spec_from_file_location('act_source_gate',gate_path)
    gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
    output.mkdir();durable_new(output/'OPEN.json',dict(fixture_root=2036102999,identity=identity,contract_sha256=digest(contract)))
    status=gate.run(package,output/'native',decision['source_contract'],time.time()+180)
    if status!='PASS_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION':
        raise ValueError('Actual source replay failed; all formal units remain NOT_RUN')
    from scripts.colab_cli_20261020 import saved_timing_native as loader
    from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy
    from research.pusht_act_pool_20261021.portable_unit.vendor_act import tensor_digest
    _,trace,frames=loader.load_fixture(package/'qualification_fixture.tar',decision['source_contract']['fixture_sha256'])
    inputs=observation_numpy(frames[0]['pixels'],np.asarray(trace['states'][0]['joint_state'],np.float32),stats)
    batch={k:torch.from_numpy(v[None]).to('cuda') for k,v in inputs.items()}
    before=tensor_digest(model.state_dict());event,counts=event_writer(output/'NEURAL_EVENTS.jsonl',{'query_entered':3})
    rows={}
    for arm in ARMS:
        serving=Serving(model,arm,identity,stats['action'],event_sink=event)
        try:
            serving.reset('qualification:'+arm,1000)
            row=serving.step(batch)
            if row['query_count']!=1 or any(v['s']!=0 or v['j']!=0 for v in row['contributions']):
                raise ValueError('Serving state crossed an arm boundary')
            rows[arm]=dict(row=row,predictions=serving.predictions,executed_on_native=False)
        finally:serving.close()
    if counts.get('query_entered')!=3 or counts.get('query_returned')!=3 or tensor_digest(model.state_dict())!=before:
        raise ValueError('Actual qualification query/model identity differs')
    result=dict(status='FORMAL_NATIVE_CALLER_PREFIX_PASS',identity=identity,source_result_sha256=file_sha(output/'native/RESULT.json'),
                contract_sha256=digest(contract),arms=rows,counts=counts,native_output_actions_executed=0,
                formal_units_opened=0,optimizer_updates=0)
    durable_new(output/'RESULT.json',result)
    return result
