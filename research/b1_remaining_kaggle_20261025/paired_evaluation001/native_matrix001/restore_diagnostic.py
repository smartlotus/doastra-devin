"""Reuse the exact historical first-model offline16; no model or provider calls."""
import json
import os
import tarfile
from pathlib import Path
from .contract import read, sha, verify_diagnostic

ROOT=Path(__file__).resolve().parents[4]
ARCHIVE_SHA='ed807630ce127e3dcfcb5e04697d4cfb124db4fba23084ebb1f9c888d4140f7c'
ACCEPTANCE_SHA='aff9223e7f2ff5728478a4613dd0586bed44d57e59a38ea1982f15eba27b4ffb'
MODEL='dose30_seed886101'


def restore(destination):
    source=ROOT/'.runtime/b1_remaining_20261024/integration003/package/evidence/predecessor'
    archive=source/'STUDENT_RESULT.tar';acceptance=source/'FINAL_ACCEPTANCE_RECOVERED.json'
    if sha(archive)!=ARCHIVE_SHA or sha(acceptance)!=ACCEPTANCE_SHA:
        raise ValueError('Original historical evidence differs')
    accepted=read(acceptance);receipt=accepted['provider']
    if (accepted['independent_archive_sha256']!=ARCHIVE_SHA or receipt['sha256']!=ARCHIVE_SHA or
            receipt['bytes']!=archive.stat().st_size or not accepted['final']['student_delivery']['offline_complete']):
        raise ValueError('Historical acceptance does not bind complete offline evidence')
    registry=read(ROOT/'reports/b1_remaining_kaggle_20261025/paired_evaluation001/native_model_inputs001/MODEL_INPUTS.json')
    model=registry['models'][MODEL]['expected']
    base=Path(destination).resolve();base.relative_to(ROOT)
    base.mkdir(parents=True,exist_ok=False);directory=base/'model_offline16';directory.mkdir()
    with tarfile.open(archive) as stream:
        members=stream.getmembers()
        names=['RESULT.json','OPENED.json']+[f'FRAME_{i:02d}_{kind}.json' for i in range(16) for kind in ('STARTED','RESULT')]
        for name in names:
            hits=[m for m in members if m.name=='offline_prefix/'+name]
            if len(hits)!=1 or not hits[0].isfile() or hits[0].size>65536:
                raise ValueError('Original bounded diagnostic member differs')
            with stream.extractfile(hits[0]) as source_file,(directory/name).open('xb') as out:
                out.write(source_file.read())
    os.link(archive,directory/'PROVIDER_ARCHIVE.tar')
    with (directory/'PROVIDER_RECEIPT.json').open('x') as out:json.dump(receipt,out,indent=2)
    ref=dict(result_sha256=sha(directory/'RESULT.json'),provider_receipt_sha256=sha(directory/'PROVIDER_RECEIPT.json'),
             persistence_kind='ARCHIVE_MEMBER',archive_path='model_offline16/PROVIDER_ARCHIVE.tar',archive_prefix='offline_prefix')
    verify_diagnostic(base,dict(offline16={MODEL:ref},models={MODEL:model}),MODEL)
    result=dict(status='HISTORICAL_OFFLINE16_REUSED_WITH_ORIGINAL_ARCHIVE_RECEIPT',model_id=MODEL,reference=ref,
                source_archive_sha256=ARCHIVE_SHA,source_acceptance_sha256=ACCEPTANCE_SHA,
                new_model_queries=0,new_native_calls=0,new_provider_calls=0,
                original_provider_receipt_preserved=True,remaining_new_models=[m for m in registry['models'] if m!=MODEL])
    with (base/'RESTORED.json').open('x') as out:json.dump(result,out,indent=2)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True)
    print(json.dumps(restore(p.parse_args().destination)))
