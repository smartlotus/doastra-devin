"""Read the four original final5000 artifacts without constructing an optimizer."""
import hashlib
import json
from pathlib import Path
import tarfile
from research.pusht_act_pool_20261021.portable_unit.manifest import digest


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def validate(root,bindings,training,model_id):
    root=Path(root).resolve();paths={}
    required={'model_manifest','model_provider_ref','final_archive','checkpoint','final_receipt',
              'training_run','training_terminal','data_manifest','config','backbone'}
    if set(bindings)!=required:raise ValueError('Exact final model input inventory required')
    for key,row in bindings.items():
        path=(root/row['path']).resolve();path.relative_to(root)
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Bound model input changed: '+key)
        paths[key]=path
    # LeRobot loads this fixed basename from the directory, not the passed filename.
    if paths['config'].name!='config.json':raise ValueError('Actual model loader requires config.json')
    def read(key):return json.loads(paths[key].read_bytes())
    item=next((v for v in training['experiment']['model_order'] if v['id']==model_id),None)
    if item is None:raise ValueError('Unregistered model')
    m=read('model_manifest')
    expected=dict(schema='doastra.pusht.act-final.v1',status='FINAL_5000_PROVIDER_VERIFIED',model_id=model_id,
                  dose=item['dose'],seed=item['seed'],step=5000,training_contract_id=training['contract_id'])
    if any(m.get(k)!=v for k,v in expected.items()) or type(m['step']) is not int:
        raise ValueError('Registered final5000 identity differs')
    for key in ('source_sha256','data_manifest_sha256','normalization_sha256','selection_sha256','config_sha256'):
        if m.get(key)!=training[key]:raise ValueError('Original training provenance differs: '+key)
    for key,source in (('data_manifest','data_manifest_sha256'),('config','config_sha256')):
        if bindings[key]['sha256']!=training[source]:raise ValueError('Actual scientific input differs')
    backbone=training['input_assets'][training['runtime']['backbone']]
    if any(bindings['backbone'][k]!=backbone[k] for k in ('sha256','bytes')):raise ValueError('Pinned backbone differs')
    statistics=read('data_manifest')['stats']
    if digest(statistics)!=m['normalization_sha256']:raise ValueError('Actual normalization differs')
    identity=digest({k:m[k] for k in ('training_contract_id','data_manifest_sha256','model_id','seed','dose','platform')})
    if m['identity']!=identity:raise ValueError('Canonical training identity differs')
    run,terminal,final=read('training_run'),read('training_terminal'),read('final_receipt')
    if any(v.get('identity')!=identity for v in (run,terminal,final)):raise ValueError('Original receipt identity differs')
    if any(v.get('training_contract_id')!=training['contract_id'] for v in (run,terminal)):
        raise ValueError('Original receipt training contract differs')
    if terminal.get('status')!='COMPLETE_FIXED_FINAL' or terminal.get('step')!=5000 or final.get('step')!=5000:
        raise ValueError('Only completed fixed5000 is eligible')
    if (final.get('status')!='COMMITTED' or final.get('schema')!='doastra.round2.checkpoint.v1'
            or final['sha256']!=m['checkpoint_sha256'] or final['bytes']!=m['checkpoint_bytes']
            or sha(paths['final_receipt'])!=m['final_receipt_sha256']
            or sha(paths['checkpoint'])!=final['sha256'] or paths['checkpoint'].stat().st_size!=final['bytes']):
        raise ValueError('Original full checkpoint receipt differs')
    for key,asset in (('final_receipt','final_receipt_asset'),('training_run','run_asset'),('training_terminal','terminal_asset')):
        if any(bindings[key][k]!=m[asset][k] for k in ('bytes','sha256')):raise ValueError('Original metadata bytes differ')
    provider=read('model_provider_ref')
    if (sha(paths['model_provider_ref'])!=m['provider_ref_sha256']
            or provider.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not provider.get('file_id')
            or provider.get('sha256')!=bindings['final_archive']['sha256']
            or provider.get('bytes')!=bindings['final_archive']['bytes']
            or provider.get('checkpoint_sha256')!=final['sha256'] or provider.get('identity')!=identity):
        raise ValueError('Original provider archive identity differs')
    expected_members={final['object']:paths['checkpoint'],'FINAL_COMMITTED.json':paths['final_receipt'],
                      'RUN.json':paths['training_run'],'TERMINAL.json':paths['training_terminal']}
    with tarfile.open(paths['final_archive']) as archive:
        if len(archive.getmembers())!=4 or set(archive.getnames())!=set(expected_members):raise ValueError('Final archive inventory differs')
        for name,path in expected_members.items():
            member=archive.getmember(name)
            if not member.isfile() or member.size!=path.stat().st_size:raise ValueError('Original archive member differs')
            h=hashlib.sha256()
            with archive.extractfile(member) as stream:
                for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
            if h.hexdigest()!=sha(path):raise ValueError('Archive and extracted original bytes differ')
    return paths,m,statistics


def load(root,bindings,training,model_id,event):
    paths,m,stats=validate(root,bindings,training,model_id)
    import importlib.metadata as md
    import torch
    from lerobot.policies.act import modeling_act
    from research.pusht_act_pool_20261021.portable_unit.vendor_act import make_model
    from research.pusht_act_pool_20261021.portable_unit.state import fingerprint
    if not torch.cuda.is_available() or md.version('lerobot')!='0.4.4':raise ValueError('Qualified CUDA/LeRobot runtime required')
    if sha(modeling_act.__file__)!='69301fff11cbb8f4ba7bfe473a55ba488c3d2f89c25ecdfe512347a93b4ad04f':
        raise ValueError('Actual native ACT implementation differs')
    event('model_load_entered',dict(model_id=model_id,checkpoint_sha256=m['checkpoint_sha256']))
    saved=torch.load(paths['checkpoint'],map_location='cpu',weights_only=False)
    if (saved['step']!=5000 or saved['identity']!=m['identity'] or saved['platform']!=m['platform']
            or saved['precision']!='fp32' or saved['scaler'] is not None or saved['sampled_windows']!=80000):
        raise ValueError('Full final capsule metadata differs')
    model=make_model(m['seed'],paths['config'],paths['backbone']);model.load_state_dict(saved['model'],strict=True);del saved
    if fingerprint(model.state_dict())!=m['tensor_fingerprint']:raise ValueError('Actual tensor fingerprint differs')
    model.eval();model.requires_grad_(False)
    identity={k:m[k] for k in ('model_id','dose','seed','step','checkpoint_sha256','normalization_sha256')}
    event('strict_model_load_returned',identity)
    return model,stats,identity
