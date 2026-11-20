"""Predict restored contract bytes from metadata without claiming asset presence."""
import copy
import hashlib
import json
from research.act_time_20261021.formal_contract import read,file_sha,digest
from .model_archive import download_source


def encode(value):
    return json.dumps(value,indent=2,allow_nan=False).encode('utf8')


def prediction(root,contract):
    expected=download_source(root,contract)
    ref=contract['bindings']['data_manifest'];path=root/ref['path']
    if file_sha(path)!=ref['sha256']:raise ValueError('Original dataset manifest differs')
    manifest=read(path);name=manifest['data']['selection_asset']
    rows=[r for r in manifest['assets'] if r['relative_path']==name]
    if name!='data/SELECTION_24_96.json' or len(rows)!=1:
        raise ValueError('Unique original selection metadata required')
    model=read(root/contract['bindings']['model_manifest']['path'])
    if rows[0]['sha256']!=model['selection_sha256']:
        raise ValueError('Original model selection identity differs')
    restored=copy.deepcopy(contract)
    restored['bindings']['checkpoint']=dict(status='BOUND',**expected['checkpoint'])
    restored['bindings']['selection']=dict(status='BOUND',path='inputs/model/SELECTION_24_96.json',
        bytes=rows[0]['size_bytes'],sha256=rows[0]['sha256'])
    restored['status']='ASSETS_VERIFIED_NOT_NATIVE_QUALIFIED'
    raw=encode(restored)
    return dict(status='EXPECTED_BYTES_NOT_MATERIALIZED',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
        scientific_scope_sha256=digest(contract['scientific_scope']))
