"""Pre-submit revision for the provider-expanded original five-member ZIP."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import uuid
import zipfile
from . import provider_cpu_probe as p

REV = p.BASE / 'layout_revision001'
OLD_PREPARED = '72176bf1fcf12ec266bd5e174a545673e968d540f2a04f87a3f4ed12e89a5840'
OLD_NOTEBOOK = 'd287c1e64cd643ce55b79c1d01f698643ba022eacb64e325a5ef246c8ff72f66'
OLD_MODULE = '9f0ff6797eb463585e01f680a3bcc5e0ab0fa04e3142bb0a34d39f4fad398005'
UPLOAD_INTENT = '761b81901b6b4839d0b7ec8c2b3ca090e9fa2c0d99b05a5609cc6ef5f35e4c64'


def parent_identity():
    expected = {p.BASE/'PREPARED.json': OLD_PREPARED, p.BASE/'notebook.ipynb': OLD_NOTEBOOK,
        REV/'provider_cpu_probe.before.py': OLD_MODULE, p.BASE/'upload/INTENT.json': UPLOAD_INTENT}
    for path, digest in expected.items():
        if p.sha(path) != digest: raise ValueError('Historical identity changed: '+str(path))


def freeze():
    if (p.BASE/'lifecycle').exists(): raise ValueError('Pre-submit revision forbidden after lifecycle creation')
    parent_identity()
    archive = p.BASE/'input'/p.ZIP_NAME
    if p.sha(archive) != p.ZIP_SHA: raise ValueError('Original archive changed')
    with zipfile.ZipFile(archive) as z:
        files = {name: dict(bytes=z.getinfo(name).file_size,
            sha256=hashlib.sha256(z.read(name)).hexdigest()) for name in z.namelist()}
    expected_sizes = {'python3.13_amd64.changes':8923,
        'packages/libpython3.13-stdlib_3.13.16-1+noble1_amd64.deb':2909938,
        'packages/libpython3.13_3.13.16-1+noble1_amd64.deb':2302824,
        'packages/python3.13-venv_3.13.16-1+noble1_amd64.deb':1732340,
        'packages/python3.13_3.13.16-1+noble1_amd64.deb':2306336}
    if {k:v['bytes'] for k,v in files.items()} != expected_sizes:
        raise ValueError('Original archive differs from observed expanded provider index')
    notebook = p.read(p.BASE/'notebook.ipynb')
    cell = next(c for c in notebook['cells'] if c['cell_type']=='code')
    old = ''.join(cell['source'])
    prefix = old.split('from pathlib import Path',1)[0]
    tail = old[old.index('namespace={'):]
    body = ('from pathlib import Path\nimport hashlib\n'
        'matches=list(Path("/kaggle/input").rglob("python3.13_amd64.changes"))\n'
        'assert len(matches)==1,"Mount exactly one original expanded runtime input"\n'
        'assets=matches[0].parent\n'
        f'expected={files!r}\n'
        'assert {q.relative_to(assets).as_posix() for q in assets.rglob("*") if q.is_file()}==set(expected)\n'
        'for name,item in expected.items():\n'
        ' path=assets/name\n'
        ' assert path.stat().st_size==item["bytes"]\n'
        ' assert hashlib.sha256(path.read_bytes()).hexdigest()==item["sha256"]\n')
    cell['source'] = (prefix+body+tail).splitlines(keepends=True)
    p.code_identity(notebook)
    p.atomic(REV/'notebook.ipynb',notebook)
    value = dict(p.read(p.BASE/'PREPARED.json'), notebook_sha256=p.sha(REV/'notebook.ipynb'),
        module_sha256=p.sha(p.__file__), layout_module_sha256=p.sha(__file__),
        parent_prepared_sha256=OLD_PREPARED, parent_notebook_sha256=OLD_NOTEBOOK,
        parent_module_sha256=OLD_MODULE, upload_intent_sha256=UPLOAD_INTENT,
        create_response_sha256=p.sha(p.BASE/'upload/CREATE_RESPONSE.json'),
        layout='PROVIDER_EXPANDED_ORIGINAL_FIVE_MEMBERS', files=files)
    p.atomic(REV/'PREPARED.json',value)
    return check()


def check():
    parent_identity(); value=p.read(REV/'PREPARED.json')
    if (value['module_sha256']!=p.sha(p.__file__) or value['layout_module_sha256']!=p.sha(__file__)
            or value['notebook_sha256']!=p.sha(REV/'notebook.ipynb')
            or value['create_response_sha256']!=p.sha(p.BASE/'upload/CREATE_RESPONSE.json')
            or value['dataset_metadata_sha256']!=p.sha(p.BASE/'input/dataset-metadata.json')
            or p.sha(p.BASE/'input'/p.ZIP_NAME)!=p.ZIP_SHA):
        raise ValueError('Pre-submit layout revision drift')
    if (value['ref'],value['dataset'],value['wall_seconds'])!=(p.REF,p.DATASET,600):
        raise ValueError('Fixed CPU scope changed')
    p.code_identity(p.read(REV/'notebook.ipynb'))
    return value


def input_readback(api):
    value=check(); expected=value['files']
    if p.metadata(api,p.DATASET)!=dict(private=True,version=1):
        raise ValueError('Original private dataset version1 required')
    actual=p.indexed_files(api,p.DATASET+'/1')
    if actual!={k:v['bytes'] for k,v in expected.items()}:
        raise ValueError('Expanded provider index differs from frozen five-member layout')
    destination=REV/'readback'; destination.mkdir(exist_ok=True)
    for name,item in expected.items():
        target=destination/name
        if not target.exists():
            attempt=REV/'downloads'/uuid.uuid4().hex;attempt.mkdir(parents=True)
            with contextlib.redirect_stdout(io.StringIO()):
                api.dataset_download_file(p.DATASET+'/1',name,path=str(attempt),quiet=True,force=False,unzip=False)
            candidate=attempt/name
            zipped=candidate.with_suffix(candidate.suffix+'.zip')
            if not candidate.exists() and zipped.is_file():
                with zipfile.ZipFile(zipped) as z:
                    if z.namelist() not in ([name],[Path(name).name]):raise ValueError('Unexpected download envelope')
                    with candidate.open('xb') as f:f.write(z.read(z.namelist()[0]))
            if candidate.stat().st_size!=item['bytes'] or p.sha(candidate)!=item['sha256']:
                raise ValueError('Expanded member checksum mismatch: '+name)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(candidate,target)
        if target.stat().st_size!=item['bytes'] or p.sha(target)!=item['sha256']:
            raise ValueError('Retained member checksum mismatch: '+name)
    if p.metadata(api,p.DATASET)!=dict(private=True,version=1):raise ValueError('Dataset changed during readback')
    return p.publish(REV/'READBACK.json',dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',
        ref=p.DATASET+'/1',layout=value['layout'],files=expected,
        original_archive_sha256=p.ZIP_SHA,revision_sha256=p.sha(REV/'PREPARED.json')))


if __name__=='__main__':
    print(json.dumps(freeze(),indent=2))
