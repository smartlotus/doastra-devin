"""Combine actual metadata with the existing formal36 native/source packager."""
import json
from pathlib import Path
import shutil
from research.act_time_20261021.formal_package import build
from research.act_time_20261021.formal_contract import read, file_sha, validate, digest
from .prepare_contract import prepare, ROOT


def assemble(destination):
    destination=Path(destination).resolve()
    destination.relative_to(ROOT/'reports/act_time_20261021')
    # Existing packager seals WorldA/scene and qualification sources and checks
    # relocated production preflight refuses still-unbound assets.
    original=build(ROOT,destination)
    metadata=destination.with_name(destination.name+'_metadata')
    prepare(metadata)
    c=read(metadata/'CONTRACT.json');native=read(destination/'CONTRACT.json')
    for key,ref in c['bindings'].items():
        if ref['status']!='BOUND':continue
        source=metadata/ref['path'];target=destination/ref['path']
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if file_sha(target)!=ref['sha256']:raise ValueError('Existing package asset collision')
        else:shutil.copyfile(source,target)
    for key in ('native_package',):c['bindings'][key]=native['bindings'][key]
    for key in ('source_sha256','native_qualification','native_calls_per_unit_caps','native_calls_all36_caps','query_caps'):
        c[key]=native[key]
    backbone=ROOT/'deliverables/pusht_round2_20261020_v1/act_training_source/model_assets/resnet18-f37072fd.pth'
    expected='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
    if file_sha(backbone)!=expected:raise ValueError('Pinned backbone bytes differ')
    target=destination/'inputs/model/resnet18-f37072fd.pth'
    shutil.copyfile(backbone,target)
    c['bindings']['backbone']=dict(status='BOUND',path=target.relative_to(destination).as_posix(),
        bytes=target.stat().st_size,sha256=file_sha(target))
    missing=validate(c,destination,require_bound=False)
    # Preserve the initial packager's contract instead of silently replacing history.
    (destination/'CONTRACT_METADATA_BOUND.json').write_text(json.dumps(c,indent=2)+'\n')
    result=dict(status='NATIVE_SOURCES_BACKBONE_AND_METADATA_BOUND_NOT_LAUNCHABLE',
        missing=missing,contract_sha256=file_sha(destination/'CONTRACT_METADATA_BOUND.json'),
        scientific_scope_sha256=digest(c['scientific_scope']),original_package=original,
        model_loads=0,native_calls=0,cloud_calls=0,
        remaining='Download exact checkpoint and original selection; integrate restoration before full preflight, joint environment, qualification and host admission')
    (destination/'ASSEMBLED.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    import sys
    r=assemble(sys.argv[1]);print(json.dumps({k:r[k] for k in ('status','missing','model_loads','native_calls')}))
