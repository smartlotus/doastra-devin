"""Join 32 existing readbacks and two exact Range finalizations; never download."""
import argparse
import json
from pathlib import Path
import time
from research.b2_kaggle_20261026.readback039 import adapter as old

ROOT=old.ROOT
STAGE_SHA='24a8a214599e92774282208d32dddf8a77bc28913118d8ea023b7d7e96c25fdd'
PARTIAL=ROOT/'reports/b2_kaggle_20261026/readback052/PARTIAL_READBACK_032.json'
OUT=ROOT/'reports/b2_kaggle_20261026/readback068'

def accept(finalizations,destination):
    destination=Path(destination).resolve();destination.relative_to(OUT.resolve())
    from research.b2_kaggle_20261026.execution036.root_actions import check
    stage=check(old.BASE)
    if old.sha(old.BASE/'STAGING.json')!=STAGE_SHA:raise ValueError('STAGING_CHANGED')
    if (old.BASE/'upload/READBACK.json').exists():raise FileExistsError('ALREADY_ACCEPTED')
    partial=old.read(PARTIAL)
    if partial['dataset_ref']!=old.REF or partial['staging_sha256']!=STAGE_SHA:raise ValueError('PARTIAL_IDENTITY')
    paths={k:(ROOT/v['path']).resolve() for k,v in partial['verified_files'].items()}
    if len(paths)!=32 or len(finalizations)!=2:raise ValueError('EXACT_32_PLUS_2_REQUIRED')
    receipt_hashes={}
    for name in finalizations:
        p=Path(name).resolve();p.relative_to(ROOT)
        r=old.read(p)
        if (r['status']!='SHA_VERIFIED' or r['original_sha_verified'] is not True
            or r['ref']!=old.REF or r['staging_sha256']!=STAGE_SHA
            or r['file'] not in ('libLLVM.so.20.1','libicudata.so.74.2')
            or r['file'] in paths):raise ValueError('FINALIZATION_IDENTITY')
        directory=Path(r['private_payload_directory']).resolve()
        directory.relative_to(ROOT/'.runtime/kaggle_adapter_20261024/private/transport043')
        candidates=[x for x in (directory/'assembled.bin',directory/'payload.bin') if old.valid(x,stage['files'][r['file']])]
        if len(candidates)!=1:raise ValueError('EXACT_VERIFIED_PAYLOAD_REQUIRED')
        paths[r['file']]=candidates[0];receipt_hashes[str(p.relative_to(ROOT))]=old.sha(p)
    if set(paths)!=set(stage['files']):raise ValueError('FULL_MEMBERS_REQUIRED')
    for name,path in paths.items():
        path.relative_to(ROOT)
        if not old.valid(path,stage['files'][name]):raise ValueError('LOCAL_BYTES_CHANGED:'+name)
    destination.mkdir(parents=True,exist_ok=False)
    old.write(destination/'INTENT.json',dict(ref=old.REF,staging_sha256=STAGE_SHA,read_only_provider=True,download_calls=0))
    deadline=time.monotonic()+180
    def identity():
        remaining=deadline-time.monotonic()
        if remaining<=0:raise TimeoutError('READBACK_BOUND')
        if old.bounded('metadata',None,min(60,remaining))!=dict(private=True,version=1):raise ValueError('PRIVATE_VERSION_CHANGED')
        remaining=deadline-time.monotonic()
        if remaining<=0:raise TimeoutError('READBACK_BOUND')
        if old.bounded('index',None,min(60,remaining))!={k:v['bytes'] for k,v in stage['files'].items()}:raise ValueError('INDEX_CHANGED')
    try:
        identity()
        for name,path in paths.items():
            if not old.valid(path,stage['files'][name]):raise ValueError('FINAL_BYTES_CHANGED')
        identity()
        if old.sha(old.BASE/'STAGING.json')!=STAGE_SHA or time.monotonic()>deadline:raise ValueError('STAGING_OR_DEADLINE_CHANGED')
        receipt=dict(status='PRIVATE_VERSION1_FULL_BYTES_VERIFIED',ref=old.REF,files=stage['files'],staging_sha256=STAGE_SHA)
        old.write(destination/'PROVENANCE.json',dict(paths={k:str(v) for k,v in paths.items()},partial_sha256=old.sha(PARTIAL),finalization_receipts=receipt_hashes))
        old.write(destination/'READBACK.json',receipt)
        old.write(old.BASE/'upload/READBACK.json',receipt)
        return dict(status=receipt['status'],files=len(paths),provider_mutations=0,download_calls=0)
    except Exception as e:
        old.write(destination/'ERROR.json',dict(error_type=type(e).__name__,status='NOT_ACCEPTED_NO_SUBMIT'))
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--finalization',action='append',required=True);p.add_argument('--destination',required=True);a=p.parse_args()
    print(json.dumps(accept(a.finalization,a.destination)))
