"""Verify a cloud input packet and recover exact reset-code sources,without imports."""
import ast
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
import time


def require(value,message):
    if not value:raise ValueError(message)


def sha_file(path,deadline):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(1024**2):
            require(time.monotonic()<deadline,'Frozen input source inspection deadline')
            digest.update(block)
    return digest.hexdigest()


def inspect(archive,manifest,pins,deadline):
    archive=Path(archive)
    require(archive.stat().st_size==pins['packet']['bytes'] and sha_file(archive,deadline)==pins['packet']['sha256'],
        'Frozen native packet bytes differ')
    require(manifest['packet']==pins['packet'],'Frozen packet manifest binding differs')
    indexed=manifest['files'];selected=pins['selected'];seen=set();texts={};total=0
    require(all(indexed[name]==pin for name,pin in selected.items()),'Frozen selected source manifest differs')
    with tarfile.open(archive,'r|') as stream:
        for entry in stream:
            name=PurePosixPath(entry.name)
            require(entry.isfile() and not name.is_absolute() and '..' not in name.parts and '\\' not in entry.name
                and entry.name not in seen and entry.name in indexed and entry.size==indexed[entry.name]['bytes'],
                'Frozen input member identity differs')
            seen.add(entry.name);digest=hashlib.sha256();parts=[];total+=entry.size
            with stream.extractfile(entry) as source:
                while block:=source.read(1024**2):
                    require(time.monotonic()<deadline,'Frozen native source member deadline')
                    digest.update(block)
                    if entry.name in selected:
                        require(sum(map(len,parts))+len(block)<=128*1024,'Selected source bound exceeded');parts.append(block)
            require(digest.hexdigest()==indexed[entry.name]['sha256'],'Frozen input member hash differs')
            if entry.name in selected:
                body=b''.join(parts);text=body.decode('utf8');require(text.encode('utf8')==body,'Source text roundtrip differs')
                if entry.name.endswith('.py'):ast.parse(body)
                texts[entry.name]=dict(selected[entry.name],source_utf8=text)
    require(seen==indexed.keys() and texts.keys()==selected.keys(),'Frozen input member missing')
    return dict(schema='ab-a-next-frozen-reset-source-inspection-v1',status='FROZEN_PACKET_ALL_MEMBERS_VERIFIED_SOURCES_RECOVERED',
        archive=pins['packet'],manifest_sha256=pins['manifest_sha256'],source_dataset=pins['dataset_source'],
        verified_members=len(seen),verified_member_bytes=total,selected_sources=texts,
        imported_environment=False,model_loads=0,native_calls=0,renders=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,
        reset_generator_semantics_audited=False,physical_configuration_bridge_qualified=False,
        inputs_pinned=False,automatic_replay=False)


def run(work,pins,deadline):
    manifest_body=(Path(work)/'NATIVE_MANIFEST.json').read_bytes()
    require(hashlib.sha256(manifest_body).hexdigest()==pins['manifest_sha256'],'Exact frozen native manifest differs')
    candidates=list(Path('/kaggle/input').rglob('NATIVE_PACKET.tar.bin'))
    require(len(candidates)==1,'One explicit mounted frozen native packet required')
    return inspect(candidates[0],json.loads(manifest_body),pins,deadline)
