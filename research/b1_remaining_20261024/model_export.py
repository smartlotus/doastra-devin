"""Export the next actual fixed10000 without pretending six models are done."""
from pathlib import Path
from research.b1_formal30_20261024.runtime import create,prepare_child
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,digest,atomic
from research.pusht_formal_act_20261024.portable_unit.checkpoint_store import receipt_metadata

MODEL='dose120_seed886101'


def inspect(base,root,outer,data):
    base,root=Path(base).resolve(),Path(root).resolve()
    from research.b1_remaining_20261024.completed_prefix import scoped_order
    scoped_order(root,outer,data)
    if outer['execution_scope']['allowed_model_ids']!=[MODEL]:raise ValueError('Exact next-model scope required')
    run=base/'runs'/data['experiment']['campaign_id'];folder=run/'models'/MODEL
    child=base/'children'/(run.name+'_train')
    owner=read(child/'OWNER.json');ended=read(child/'EXIT.json');intent=read(child/'INTENT.json')
    argv=intent['argv']
    for flag,value in [('--root',str(root)),('--run',str(run)),('--mode','train'),('--model-id',MODEL)]:
        if argv.count(flag)!=1 or argv[argv.index(flag)+1]!=value:raise ValueError('Original training dispatch differs')
    if ended.get('child')!=owner or ended.get('exit_code')!=0 or ended.get('stdout_closed') is not True:
        raise ValueError('Actual training child closure required')
    if (run/'OWNER.json').exists():raise ValueError('Training writer has not released ownership')
    meta=read(run/'RUN.json');result=read(folder/'RESULT.json');state=read(run/'STATUS.json')
    if (meta['outer_contract']!=outer['contract_id'] or meta['cubeplace_contract']!=data['contract_id']
            or meta['formal'] is not True or result.get('status')!='COMPLETE_FIXED_FINAL'
            or result.get('step')!=10000 or result.get('sampled_windows')!=40000
            or state.get('event')!='MODEL_COMPLETE' or state.get('step')!=10000):
        raise ValueError('Actual first fixed10000 completion required')
    receipt=Path(result['checkpoint']).resolve()
    if receipt.parent!=(folder/'checkpoints').resolve() or state.get('receipt')!=str(receipt):
        raise ValueError('Exact final checkpoint required')
    record=receipt_metadata(receipt,result['identity'])
    if record['step']!=10000 or record['platform']!=meta['platform']:
        raise ValueError('Final capsule metadata differs')
    return run,result,receipt,record


def export(base,root,destination):
    # Invoke only in a separate deployment interpreter, after training EXIT.
    from cubeplace_unit.worker import load_inputs,basis
    from cubeplace_unit.inference_export import serialize
    root,destination=Path(root).resolve(),Path(destination).resolve()
    if destination.exists():raise FileExistsError('Immutable export already exists')
    outer,data=load_inputs(root,formal=True)
    run,result,receipt,record=inspect(base,root,outer,data)
    item=next(v for v in data['experiment']['model_order'] if v['id']==MODEL)
    if result['identity']!=digest(dict(basis=basis(outer,data),item=item,run=run.name)):
        raise ValueError('Exact current training identity required')
    factory,boundary=create(root,outer);prepare_child(boundary)
    checkpoints=factory(dict(identity=result['identity'],run=read(run/'RUN.json')),boundary)
    proof=checkpoints.require(receipt,run/'RUN.json')
    obj=checkpoints.restore(receipt,run/'RUN.json')
    value=serialize(root,run,MODEL,destination,outer,data,result,record,obj,receipt)
    value.update(status='NEXT_FIXED10000_INFERENCE_EXPORTED_EVALUATION_PENDING',
        provider_checkpoint=proof,training_child_exit_sha256=sha(Path(base)/'children'/(run.name+'_train')/'EXIT.json'),
        engineering_cpu_probe_batches=1,engineering_cpu_probe_anchors=2,optimizer_updates=0,
        development_episodes=0,release_eligible=False)
    atomic(destination.with_suffix('.EXPORT.json'),value)
    return value


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    for name in ('base','root','destination'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();export(args.base,args.root,args.destination)
