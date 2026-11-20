"""Materialize missing formal36 assets before the original full preflight.

The caller restores the ordered dataset shards with the existing transport.
Neither an expected download identity nor metadata alone is a BOUND asset.
"""
import copy
import json
from pathlib import Path
from research.act_time_20261021.formal_contract import (
    read, file_sha, validate, validate_model_manifest, digest)
from .model_archive import restore_missing, download_source
from .selection import restore as restore_selection


def restore(root, contract_path, dataset_archive, dataset_identity, get, stop):
    root=Path(root).resolve()
    contract_path=Path(contract_path).resolve();contract_path.relative_to(root)
    original=read(contract_path)
    missing=validate(original,root,require_bound=False)
    if set(missing)!={'checkpoint','selection'}:
        raise ValueError('Only checkpoint and original selection may be missing')
    # Reject bad metadata before any network or destination mutation.
    download_source(root,original)
    manifest_path=root/original['bindings']['data_manifest']['path']
    manifest=read(manifest_path)
    model=read(root/original['bindings']['model_manifest']['path'])
    rows=[r for r in manifest['assets']
          if r['relative_path']==manifest['data']['selection_asset']]
    if len(rows)!=1 or rows[0]['sha256']!=model['selection_sha256']:
        raise ValueError('Original model and dataset selection differ')
    output=root/'CONTRACT_RESTORED.json'
    if output.exists():raise FileExistsError('Restored contract already exists')
    stop()
    selection=root/'inputs/model/SELECTION_24_96.json'
    selection_receipt=restore_selection(dataset_archive,manifest_path,selection,dataset_identity)
    stop()
    checkpoint,checkpoint_receipt=restore_missing(root,original,get,root/'model_restore')
    restored=copy.deepcopy(original)
    restored['bindings']['checkpoint']=dict(status='BOUND',**checkpoint)
    restored['bindings']['selection']=dict(status='BOUND',path=selection.relative_to(root).as_posix(),
        bytes=selection.stat().st_size,sha256=file_sha(selection))
    validate(restored,root,require_bound=True)
    validate_model_manifest(model,restored,root)
    if digest(restored['scientific_scope'])!=digest(original['scientific_scope']):
        raise ValueError('Scientific scope changed during restore')
    stop()
    restored['status']='ASSETS_VERIFIED_NOT_NATIVE_QUALIFIED'
    from .expected_contract import prediction,encode
    import hashlib
    expected=prediction(root,original);raw=encode(restored)
    if len(raw)!=expected['bytes'] or hashlib.sha256(raw).hexdigest()!=expected['sha256']:
        raise ValueError('Restored contract differs from metadata prediction')
    with output.open('xb') as f:f.write(raw)
    return dict(status=restored['status'],contract_path=output.relative_to(root).as_posix(),
        contract_sha256=file_sha(output),checkpoint=checkpoint_receipt,selection=selection_receipt,
        model_loads=0,native_calls=0,optimizer_updates=0)
