"""Restore only hash-bound training arrays; never extract arbitrary tar paths."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from .schedule import DATA_SHA, CONTRACT_ID

METADATA_SHA = {
    'cubeplace_contract.json':'9c6af02a698c03bd48e63de7932090704499c98b85cc45cfa32f036266aba096',
    'manifest.json':'ad0994a4a3ef92733a5132fa6a6e35222fe5175e822f55752fa9d8a51c8a43cf',
}


def metadata(path):
    result={}
    with tarfile.open(path,'r|*') as t:
        for m in t:
            if m.name in ('cubeplace_contract.json','manifest.json'):
                result[m.name]=t.extractfile(m).read()
                if len(result)==2:break
    if len(result)!=2:raise ValueError('Missing frozen metadata')
    if any(hashlib.sha256(raw).hexdigest()!=METADATA_SHA[name] for name,raw in result.items()):
        raise ValueError('Frozen metadata bytes differ')
    contract=json.loads(result['cubeplace_contract.json'])
    if contract['contract_id']!=CONTRACT_ID:raise ValueError('Wrong training contract')
    return result,contract


def training_files(contract):
    ids=contract['data']['expanded_ids'];wanted={}
    if len(ids)!=120 or len(set(ids))!=120:raise ValueError('Expected120 training IDs')
    rows={r['id']:r for r in contract['episodes']}
    for k in ids:
        for feature in ('action','observation.state','observation.images.cam_top','observation.images.cam_side'):
            ref=rows[k]['files'][feature];rel=PurePosixPath(ref['path'])
            if rel.is_absolute() or '..' in rel.parts or '\\' in str(rel) or ':' in str(rel):
                raise ValueError('Unsafe training path')
            if str(rel) in wanted:raise ValueError('Repeated training member')
            wanted[str(rel)]=ref['sha256']
    return wanted


def stage(archive_path,destination):
    with Path(archive_path).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=DATA_SHA:raise ValueError('Archive differs')
    values,contract=metadata(archive_path);wanted=training_files(contract)
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    seen=set()
    with tarfile.open(archive_path,'r|*') as t:
        for m in t:
            if m.name not in wanted:continue
            if not m.isfile() or m.name in seen:raise ValueError('Unsafe/repeated member')
            raw=t.extractfile(m).read()
            if hashlib.sha256(raw).hexdigest()!=wanted[m.name]:raise ValueError('Member differs')
            p=destination/m.name;p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as f:f.write(raw)
            seen.add(m.name)
    if seen!=set(wanted):raise ValueError('Missing training member')
    for name,raw in values.items():
        with (destination/name).open('xb') as f:f.write(raw)
    receipt={'archive_sha256':DATA_SHA,'metadata_sha256':{k:hashlib.sha256(v).hexdigest() for k,v in values.items()},
             'training_files':len(seen),'held_out_arrays':0}
    (destination/'STAGING.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    return receipt


def verify_staged(root):
    root=Path(root);receipt=json.loads((root/'STAGING.json').read_text())
    if receipt['archive_sha256']!=DATA_SHA:raise ValueError('Wrong staged archive')
    for name in ('cubeplace_contract.json','manifest.json'):
        if (receipt['metadata_sha256'][name]!=METADATA_SHA[name] or
                hashlib.sha256((root/name).read_bytes()).hexdigest()!=METADATA_SHA[name]):
            raise ValueError('Staged metadata changed')
    contract=json.loads((root/'cubeplace_contract.json').read_text())
    if contract['contract_id']!=CONTRACT_ID:raise ValueError('Contract changed')
    for name,expected in training_files(contract).items():
        with (root/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError('Staged input changed')
    return contract,json.loads((root/'manifest.json').read_text())
