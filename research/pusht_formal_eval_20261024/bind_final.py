"""Derive cold-restore expectations from original metadata, without claiming a GET."""
from pathlib import Path, PurePosixPath
from .ledger import read
from research.pusht_act_pool_20261021.portable_unit.manifest import digest
from .models import sha


def expected_bindings(metadata, destination, shared, training, model_id):
    metadata = Path(metadata)
    destination = PurePosixPath(destination)
    if destination.is_absolute() or '..' in destination.parts or '\\' in str(destination):
        raise ValueError('Relative cloud model directory required')
    names = dict(model_manifest='MODEL_MANIFEST.json', model_provider_ref='CHECKPOINT_PROVIDER_REF.json',
                 final_receipt='FINAL_COMMITTED.json', training_run='RUN.json', training_terminal='TERMINAL.json')
    values = {key: read(metadata / name) for key, name in names.items()}
    model, provider = values['model_manifest'], values['model_provider_ref']
    final, run, terminal = (values[k] for k in ('final_receipt','training_run','training_terminal'))
    if (model.get('schema') != 'doastra.pusht.act-final.v1'
            or final.get('schema') != 'doastra.round2.checkpoint.v1'):
        raise ValueError('Original model and checkpoint schemas required')
    item = next((v for v in training['experiment']['model_order'] if v['id'] == model_id), None)
    if item is None or any(model.get(k) != v for k,v in dict(model_id=model_id, dose=item['dose'],
            seed=item['seed'], step=5000, status='FINAL_5000_PROVIDER_VERIFIED',
            training_contract_id=training['contract_id']).items()):
        raise ValueError('Original registered final5000 required')
    for key in ('source_sha256','data_manifest_sha256','normalization_sha256','selection_sha256','config_sha256'):
        if model.get(key) != training[key]:
            raise ValueError('Training provenance differs: ' + key)
    identity = digest({k:model[k] for k in ('training_contract_id','data_manifest_sha256','model_id','seed','dose','platform')})
    if any(v.get('identity') != identity for v in (model, provider, final, run, terminal)):
        raise ValueError('Original metadata identities disagree')
    if (run.get('item') != item or run.get('mode_family') != 'formal'
            or run.get('training_contract_id') != training['contract_id']
            or terminal.get('training_contract_id') != training['contract_id']
            or terminal.get('status') != 'COMPLETE_FIXED_FINAL' or terminal.get('step') != 5000
            or final.get('status') != 'COMMITTED' or final.get('step') != 5000):
        raise ValueError('Original completed run receipts required')
    if (sha(metadata / names['model_provider_ref']) != model['provider_ref_sha256']
            or sha(metadata / names['final_receipt']) != model['final_receipt_sha256']
            or provider.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or not provider.get('file_id') or provider.get('step') != 5000):
        raise ValueError('Original provider receipt differs')
    for key in ('sha256','bytes'):
        if final[key] != model['checkpoint_' + key] or provider['checkpoint_' + key] != final[key]:
            raise ValueError('Original checkpoint bytes disagree')
    member = provider['checkpoint_member']
    if (member != final['object'] or PurePosixPath(member).name != member or '\\' in member
            or member in ('', '.', '..', *names.values())):
        raise ValueError('Unsafe or inconsistent checkpoint member')
    bindings = {key:dict(path=str(destination/name), bytes=(metadata/name).stat().st_size,
                         sha256=sha(metadata/name)) for key,name in names.items()}
    for key, asset in (('final_receipt','final_receipt_asset'),('training_run','run_asset'),('training_terminal','terminal_asset')):
        if any(bindings[key][k] != model[asset][k] for k in ('bytes','sha256')):
            raise ValueError('Original metadata bytes disagree')
    if set(shared) != {'data_manifest','config','backbone'}:
        raise ValueError('Three explicit shared bindings required')
    for key, expected in (('data_manifest',training['data_manifest_sha256']),('config',training['config_sha256'])):
        if shared[key]['sha256'] != expected:
            raise ValueError('Shared scientific input differs')
    backbone = training['input_assets'][training['runtime']['backbone']]
    if any(shared['backbone'][k] != backbone[k] for k in ('bytes','sha256')):
        raise ValueError('Pinned backbone differs')
    if PurePosixPath(shared['config']['path']).name != 'config.json':
        raise ValueError('Native model loader requires config.json')
    bindings.update(shared)
    bindings['checkpoint'] = dict(path=str(destination/member), bytes=final['bytes'], sha256=final['sha256'])
    bindings['final_archive'] = dict(path=str(destination/'final5000.tar'), bytes=provider['bytes'], sha256=provider['sha256'])
    return bindings
