"""Export one registered fixed-final model; CPU compatibility probe, no optimization."""
import argparse,gc,shutil,tarfile
from pathlib import Path
from types import SimpleNamespace
from portable_unit.manifest import read,sha,digest,atomic,verify
from portable_unit.checkpoint_store import validate
from portable_unit.state import fingerprint
from .worker import load_inputs
from .adapter import RECIPE,dataset
from . import vendor_model


def export(root,run,model_id,destination):
    outer,data=load_inputs(root,formal=True)
    item=next(r for r in data['experiment']['model_order'] if r['id']==model_id)
    terminal=read(run/'TERMINAL.json')
    if terminal['status']!='SIX_FIXED_FINAL_MODELS_COMPLETE_EVALUATION_NOT_RUN' or (run/'OWNER.json').exists():raise ValueError('All six fixed models must be complete and previous owner exited')
    result=read(run/'models'/model_id/'RESULT.json')
    if (result['status'],result['step'])!=('COMPLETE_FIXED_FINAL',10000):raise ValueError('Wrong final model')
    receipt=Path(result['checkpoint'])
    if receipt.parent.resolve()!=(run/'models'/model_id/'checkpoints').resolve():raise ValueError('Receipt outside exact registered model')
    record,obj=validate(receipt,result['identity'])
    return serialize(root,run,model_id,destination,outer,data,result,record,obj,receipt)


def serialize(root,run,model_id,destination,outer,data,result,record,obj,receipt):
    """Original inference serialization and fixed training-anchor CPU probe."""
    import numpy as np
    import torch
    from safetensors.torch import save_file,load_file
    item=next(r for r in data['experiment']['model_order'] if r['id']==model_id)
    value=torch.load(obj,map_location='cpu',weights_only=False)
    if value['step']!=10000 or value['identity']!=result['identity'] or value['recipe']!=RECIPE or value['stats']!=data['stats']:raise ValueError('Final capsule binding mismatch')
    if destination.exists():raise FileExistsError('Immutable model export already exists')
    destination.mkdir(parents=True)
    tensors={k:v.detach().cpu().contiguous().clone() for k,v in value['model'].items()}
    tensor_identity=fingerprint(value['model']);mapping=type(value['model'])
    save_file(tensors,str(destination/'model.safetensors'))
    loaded=load_file(str(destination/'model.safetensors'))
    if fingerprint(mapping(loaded))!=tensor_identity:raise ValueError('Inference serialization differs')
    del value,tensors;gc.collect()
    training=dict(schema='doastra.b1.r2.fixed_final_training.v1',recipe=RECIPE,seed=item['seed'],dose=item['dose'],updates=10000,
        identity=result['identity'],data_contract=data['contract_id'],outer_contract=outer['contract_id'],
        normalization_fit_ids=data['data']['fit_ids'],stats_sha256=digest(data['stats']),checkpoint_sha256=record['sha256'])
    training['contract_id']=digest(training)
    atomic(destination/'TRAINING_CONTRACT.json',training);atomic(destination/'TRAINING_RESULT.json',result)
    atomic(destination/'STATS.json',data['stats']);atomic(destination/'RECIPE.json',RECIPE)
    atomic(destination/'TASK_CONTRACT.json',data['task_contract']);atomic(destination/'SOURCE_CHECKPOINT.json',record)
    for package,names in [('frozen_model',('vendor_model.py','vendor_data.py','control_memory.py','__init__.py')),
                           ('portable_unit',('manifest.py','__init__.py'))]:
        target=destination/package;target.mkdir()
        for name in names:shutil.copyfile(root/('cubeplace_unit' if package=='frozen_model' else package)/name,target/name)
    # Identical base30 anchors for both doses and every seed, never dev/confirmation.
    ds=dataset(root,data,dose=30)
    anchors=[(0,0),(0,ds.rows[0]['frames']//2)]
    batch={k:v for k,v in ds.batch(anchors,'cpu').items() if k.startswith('observation.')}
    np.savez(destination/'PROBE_INPUT.npz',**{k:v.numpy() for k,v in batch.items()})
    torch.set_num_threads(2)
    spec=SimpleNamespace(**{k:RECIPE[k] for k in ('chunk_size','action_steps','dim_model','encoder_layers','task_reference','control_memory','pretrained_backbone_weights')},device='cpu')
    policy=vendor_model.model(spec,128).float();policy.load_state_dict(loaded,strict=True);policy.eval()
    if fingerprint(policy.state_dict())!=tensor_identity:raise ValueError('Actual ACT loaded tensor differs')
    with torch.no_grad():prediction=policy.predict_action_chunk(batch)
    if prediction.shape!=(2,16,4) or not torch.isfinite(prediction).all():raise ValueError('Inference shape/finiteness')
    np.save(destination/'PROBE_EXPECTED.npy',prediction.numpy(),allow_pickle=False)
    probe=dict(status='ACTUAL_FINAL_CPU_FORWARD_PASS',shape=list(prediction.shape),optimizer_updates=0,
        train_anchors=[[ds.rows[i]['id'],t] for i,t in anchors],student_learning='NOT_EVALUATED',
        target_platform_comparison=dict(rtol=1.3e-6,atol=1e-5,scope='FP32 compatibility; no threshold relaxation'))
    atomic(destination/'INFERENCE_VERIFICATION.json',probe)
    assets=[dict(relative_path=p.relative_to(destination).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(destination.rglob('*')) if p.is_file()]
    m=dict(schema='doastra.round2.portable.v1',status='TRAINED_FINAL_INFERENCE_ONLY_NOT_RECOVERY_CAPSULE',
        bundle_kind='cubeplace_inference',line_id='branch1_cubeplace',training_contract=training['contract_id'],
        registered_model=item,step=10000,model_fingerprint=tensor_identity,source_checkpoint_sha256=record['sha256'],
        stats_sha256=digest(data['stats']),recipe_sha256=digest(RECIPE),assets=assets)
    m['contract_id']=digest(m);atomic(destination/'manifest.json',m);verify(destination)
    archive=destination.with_suffix('.tar.gz')
    with tarfile.open(archive,'x:gz',compresslevel=1) as tf:
        for p in sorted(destination.rglob('*')):
            if p.is_file():tf.add(p,arcname=p.relative_to(destination).as_posix(),recursive=False)
    return dict(model=item,archive=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,
        inference_contract=m['contract_id'],training_contract=training['contract_id'],model_sha256=sha(destination/'model.safetensors'),
        complete_recovery_receipt=str(receipt),optimizer_in_inference_package=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--model-id',required=True);p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
    result=export(a.root,a.run,a.model_id,a.destination);atomic(a.destination.with_suffix('.EXPORT.json'),result)
    import json;print(json.dumps(result,indent=2))
if __name__=='__main__':main()
